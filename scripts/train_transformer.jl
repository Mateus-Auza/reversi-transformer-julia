
using HomeworkAD
using Random
using Serialization
using Printf
using Statistics

# ============================================================
# TRAINING A BOARD-STATE TRANSFORMER FOR REVERSI
# ============================================================
#
# The model learns to predict a move from a Reversi board position.
#
# Training procedure:
#   1. Configure the model and optimizer
#   2. Load training and validation datasets
#   3. Initialize the transformer weights
#   4. Restore training if a checkpoint exists
#   5. Evaluate the initial model
#   6. Train using custom automatic differentiation and Adam
#   7. Evaluate after each epoch
#   8. Save the best model and training state
#   9. Stop early if validation loss stops improving
#
# ============================================================


function main()

    # ========================================================
    # 1. CONFIGURATION
    # ========================================================

    # Reproducible random initialization and data shuffling
    rng = MersenneTwister(42)

    # Transformer architecture
    d = 16                  # Embedding dimension
    d_ff = 32               # Feed-forward hidden dimension

    # Training hyperparameters
    learning_rate = 0.001
    epochs = 20
    batch_size = 8
    patience = 5            # Early stopping patience

    # Number of board positions
    n_train = 135120
    n_val = 33850

    # Output files
    checkpoint_dir = "checkpoints"
    mkpath(checkpoint_dir)

    best_path = joinpath(
        checkpoint_dir,
        "board_transformer_full_best.jls"
    )

    resume_path = joinpath(
        checkpoint_dir,
        "board_transformer_full_resume.jls"
    )

    history_path = joinpath(
        checkpoint_dir,
        "board_transformer_full_history.csv"
    )


    # ========================================================
    # 2. LOAD DATASETS
    # ========================================================

    println("Loading datasets...")

    all_train = deserialize("data/processed/train_board.jls")
    all_val = deserialize("data/processed/val_board.jls")

    # Use the requested number of observations, or all available
    # observations if the dataset is smaller.
    train_data = all_train[1:min(n_train, length(all_train))]
    val_data = all_val[1:min(n_val, length(all_val))]

    @assert !isempty(train_data)
    @assert !isempty(val_data)

    println("Training positions: ", length(train_data))
    println("Validation positions: ", length(val_data))


    # ========================================================
    # 3. INITIALIZE TRANSFORMER WEIGHTS
    # ========================================================
    #
    # Input:
    #   64 board squares, each represented by 4 features
    #
    # Architecture:
    #   Input embedding:    4 -> 16
    #   Self-attention:    16 -> 16
    #   Feed-forward:     16 -> 32 -> 16
    #   Output:           16 -> 1 score per square
    #
    # Flatten groups all seven weight matrices into one object.
    # This allows our custom AD implementation to differentiate
    # the loss with respect to every parameter.
    #
    # ========================================================

    weights = Flatten(
        0.1 .* randn(rng, 4, d),       # Input embedding
        0.1 .* randn(rng,4, d, d),       # Query projection W_Q
        0.1 .* randn(rng, d, d),       # Key projection W_K
        0.1 .* randn(rng, d, d),       # Value projection W_V
        0.1 .* randn(rng, d, d_ff),    # FFN expansion
        0.1 .* randn(rng, d_ff, d),    # FFN projection
        0.1 .* randn(rng, d, 1)        # Output projection
    )


    # ========================================================
    # 4. INITIALIZE ADAM OPTIMIZER
    # ========================================================
    #
    # Adam maintains two moving averages:
    #
    # m: First moment (average gradient)
    # v: Second moment (average squared gradient)
    #
    # Both have the same structure as the model weights.
    #
    # ========================================================

    m = zero(weights)
    v = zero(weights)

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    step = 0

    # Training state
    start_epoch = 1

    best_val_loss = Inf
    best_epoch = 0
    no_improvement = 0

    # Shuffle indices rather than copying the dataset
    train_order = collect(eachindex(train_data))

    # Store training metrics for every completed epoch
    history = NamedTuple[]


    # ========================================================
    # 5. RESUME TRAINING IF A CHECKPOINT EXISTS
    # ========================================================
    #
    # A resume checkpoint contains:
    #   - Model weights
    #   - Adam optimizer state
    #   - Random number generator state
    #   - Training order
    #   - Previous training history
    #
    # This allows training to continue from the next epoch.
    #
    # ========================================================

    if isfile(resume_path)

        println("\nResume checkpoint found.")

        checkpoint = deserialize(resume_path)

        # Restore model parameters
        weights = checkpoint.weights

        # Restore Adam state
        m = checkpoint.m
        v = checkpoint.v
        step = checkpoint.step

        # Restore reproducibility information
        rng = checkpoint.rng
        train_order = checkpoint.train_order

        # Restore early stopping information
        best_val_loss = checkpoint.best_val_loss
        best_epoch = checkpoint.best_epoch
        no_improvement = checkpoint.no_improvement

        # Restore previous metrics
        history = checkpoint.history

        # Continue after the last completed epoch
        start_epoch = checkpoint.epoch + 1

        # Ensure important training settings are unchanged
        @assert length(train_order) == length(train_data)
        @assert checkpoint.batch_size == batch_size
        @assert checkpoint.learning_rate == learning_rate
        @assert checkpoint.patience == patience

        println("Resuming from epoch ", start_epoch)

    else

        println("\nStarting new training run.")

    end


    # ========================================================
    # 6. EVALUATE MODEL PERFORMANCE
    # ========================================================
    #
    # For each board position:
    #   1. Compute the prediction loss
    #   2. Compute the transformer output logits
    #   3. Select the highest-scoring legal move
    #   4. Compare that move with the recorded target move
    #
    # Metrics:
    #   Loss     = Average prediction loss
    #   Accuracy = Fraction of correctly predicted moves
    #
    # Note:
    #   Move prediction accuracy is not the same as game win rate.
    #
    # ========================================================

    function evaluate(model_weights, examples)

        total_loss = 0.0
        correct_predictions = 0

        for example in examples

            # Compute prediction loss
            loss = HomeworkAD.board_state_loss(
                model_weights,
                example
            )

            total_loss += loss

            # Forward pass through the transformer
            logits = HomeworkAD.board_transformer(
                example.board,
                example.current_player,
                model_weights
            )

            # Convert output into a vector of move scores
            scores = vec(logits)

            # Only consider legal moves
            legal_moves = example.legal_tokens

            # Find the highest-scoring legal move
            best_index = argmax(scores[legal_moves])
            predicted_move = legal_moves[best_index]

            # Compare prediction with recorded target
            if predicted_move == example.target
                correct_predictions += 1
            end
        end

        average_loss = total_loss / length(examples)
        accuracy = correct_predictions / length(examples)

        return (
            loss = average_loss,
            accuracy = accuracy
        )
    end


    # ========================================================
    # 7. RANDOM LEGAL-MOVE BASELINE
    # ========================================================
    #
    # A random player chooses uniformly among legal moves.
    #
    # If a position has k legal moves, the probability of
    # selecting its recorded target move is 1/k.
    #
    # We average this probability over validation positions.
    #
    # ========================================================

    random_accuracy = mean(
        1.0 / length(example.legal_tokens)
        for example in val_data
    )

    @printf(
        "\nRandom legal-move baseline: %.2f%%\n",
        100 * random_accuracy
    )


    # ========================================================
    # 8. SAVE TRAINING HISTORY
    # ========================================================
    #
    # Save the metrics for every completed epoch in CSV format.
    #
    # ========================================================

    function save_history()

        open(history_path, "w") do io

            println(
                io,
                "epoch,train_loss,train_accuracy," *
                "val_loss,val_accuracy,seconds"
            )

            for record in history

                @printf(
                    io,
                    "%d,%.8f,%.8f,%.8f,%.8f,%.3f\n",
                    record.epoch,
                    record.train_loss,
                    record.train_accuracy,
                    record.val_loss,
                    record.val_accuracy,
                    record.seconds
                )
            end
        end
    end


    # ========================================================
    # 9. INITIAL EVALUATION (BEFORE TRAINING)
    # ========================================================
    #
    # Evaluate randomly initialized weights at epoch 0.
    #
    # This provides a baseline for measuring improvement.
    # Skip this step when resuming an existing training run.
    #
    # ========================================================

    if start_epoch == 1

        initial_train = evaluate(weights, train_data)
        initial_val = evaluate(weights, val_data)

        @printf(
            "\nEpoch 0 | Train loss: %.4f | Train acc: %.2f%% | Val loss: %.4f | Val acc: %.2f%%\n",
            initial_train.loss,
            100 * initial_train.accuracy,
            initial_val.loss,
            100 * initial_val.accuracy
        )
    end


    # ========================================================
    # 10. MAIN TRAINING LOOP
    # ========================================================
    #
    # One epoch = one complete pass through the training data.
    #
    # For each epoch:
    #   1. Shuffle training positions
    #   2. Divide them into mini-batches
    #   3. Compute average gradients using custom AD
    #   4. Update weights using Adam
    #   5. Evaluate training and validation performance
    #   6. Save checkpoints
    #   7. Check early stopping
    #
    # ========================================================

    for epoch in start_epoch:epochs

        println("\nStarting epoch $epoch / $epochs")

        epoch_start = time()

        # Randomize the order of training examples
        shuffle!(rng, train_order)

        # Number of mini-batches
        n_batches = cld(length(train_data), batch_size)


        # ----------------------------------------------------
        # 10.1 MINI-BATCH TRAINING
        # ----------------------------------------------------

        for batch_idx in 1:n_batches

            # Determine which observations belong to this batch
            start_idx = (batch_idx - 1) * batch_size + 1
            end_idx = min(batch_idx * batch_size, length(train_data))

            batch_indices = @view train_order[start_idx:end_idx]
            current_batch_size = length(batch_indices)

            # Initialize accumulated gradient to zero
            batch_gradient = zero(weights)


            # ------------------------------------------------
            # 10.2 COMPUTE THE MEAN BATCH GRADIENT
            # ------------------------------------------------
            #
            # For each example i:
            #
            #   gradient_i = ∇ L_i(weights)
            #
            # Average over the batch:
            #
            #   batch_gradient = (1/B) Σ gradient_i
            #
            # HomeworkAD.gradient uses our custom AD system.
            #
            # ------------------------------------------------

            for index in batch_indices

                example = train_data[index]

                # Differentiate loss with respect to all weights
                example_gradient = HomeworkAD.gradient(
                    w -> HomeworkAD.board_state_loss(w, example),
                    weights
                )

                # Accumulate the average gradient
                for k in eachindex(weights.components)

                    batch_gradient.components[k] .+=
                        example_gradient.components[k] ./ current_batch_size
                end
            end


            # ------------------------------------------------
            # 10.3 UPDATE WEIGHTS USING ADAM
            # ------------------------------------------------
            #
            # Adam equations:
            #
            # m_t = β1*m_(t-1) + (1-β1)*g_t
            # v_t = β2*v_(t-1) + (1-β2)*g_t²
            #
            # Bias correction:
            #
            # m_hat = m_t / (1-β1^t)
            # v_hat = v_t / (1-β2^t)
            #
            # Parameter update:
            #
            # θ_t = θ_(t-1) - η*m_hat/(sqrt(v_hat)+ε)
            #
            # ------------------------------------------------

            step += 1

            for k in eachindex(weights.components)

                # Average gradient for this weight matrix
                gradient = batch_gradient.components[k]

                # First moment: exponential moving average
                m.components[k] .=
                    beta1 .* m.components[k] .+
                    (1 - beta1) .* gradient

                # Second moment: moving average of squared gradients
                v.components[k] .=
                    beta2 .* v.components[k] .+
                    (1 - beta2) .* (gradient .^ 2)

                # Correct initialization bias
                m_hat = m.components[k] ./ (1 - beta1^step)
                v_hat = v.components[k] ./ (1 - beta2^step)

                # Update transformer parameters
                weights.components[k] .-=
                    learning_rate .* m_hat ./
                    (sqrt.(v_hat) .+ epsilon)
            end


            # ------------------------------------------------
            # 10.4 DISPLAY TRAINING PROGRESS
            # ------------------------------------------------

            if batch_idx % 2000 == 0 || batch_idx == n_batches

                @printf(
                    "  Batch %d / %d completed\n",
                    batch_idx,
                    n_batches
                )
            end
        end


        # ====================================================
        # 11. EVALUATE AFTER EACH EPOCH
        # ====================================================
        #
        # Training metrics measure fit to training positions.
        # Validation metrics measure performance on held-out
        # positions not used for parameter updates.
        #
        # ====================================================

        train_metrics = evaluate(weights, train_data)
        val_metrics = evaluate(weights, val_data)

        elapsed = time() - epoch_start

        @printf(
            "Epoch %2d | Train loss: %.4f | Train acc: %.2f%% | Val loss: %.4f | Val acc: %.2f%% | Time: %.1fs\n",
            epoch,
            train_metrics.loss,
            100 * train_metrics.accuracy,
            val_metrics.loss,
            100 * val_metrics.accuracy,
            elapsed
        )

        # Record metrics for this epoch
        push!(
            history,
            (
                epoch = epoch,
                train_loss = train_metrics.loss,
                train_accuracy = train_metrics.accuracy,
                val_loss = val_metrics.loss,
                val_accuracy = val_metrics.accuracy,
                seconds = elapsed
            )
        )


        # ====================================================
        # 12. SAVE THE BEST MODEL
        # ====================================================
        #
        # A model is considered better when its validation
        # loss is strictly lower than the previous best.
        #
        # Save only the weights and information needed for
        # evaluating or loading the best transformer.
        #
        # ====================================================

        if val_metrics.loss < best_val_loss

            best_val_loss = val_metrics.loss
            best_epoch = epoch

            # Reset early stopping counter
            no_improvement = 0

            best_checkpoint = (
                weights = deepcopy(weights),
                epoch = epoch,
                val_loss = val_metrics.loss,
                val_accuracy = val_metrics.accuracy,
                d = d,
                d_ff = d_ff
            )

            # Save to a temporary file before replacing
            # the previous best checkpoint.
            temp_path = best_path * ".tmp"

            serialize(temp_path, best_checkpoint)
            mv(temp_path, best_path; force=true)

            println("  -> New best model saved")

        else

            # Count consecutive epochs without improvement
            no_improvement += 1

            println(
                "  -> No improvement: ",
                no_improvement,
                "/",
                patience
            )
        end


        # ====================================================
        # 13. SAVE RESUMABLE TRAINING CHECKPOINT
        # ====================================================
        #
        # Unlike the best checkpoint, this saves the entire
        # training state, including Adam moments and RNG state.
        #
        # ====================================================

        resume_checkpoint = (
            weights = deepcopy(weights),
            m = deepcopy(m),
            v = deepcopy(v),
            step = step,
            rng = deepcopy(rng),
            train_order = copy(train_order),
            epoch = epoch,
            best_val_loss = best_val_loss,
            best_epoch = best_epoch,
            no_improvement = no_improvement,
            history = copy(history),
            batch_size = batch_size,
            learning_rate = learning_rate,
            patience = patience
        )

        temp_path = resume_path * ".tmp"

        serialize(temp_path, resume_checkpoint)
        mv(temp_path, resume_path; force=true)

        # Update CSV history
        save_history()

        println("  -> Resume checkpoint saved")


        # ====================================================
        # 14. EARLY STOPPING
        # ====================================================
        #
        # Stop if validation loss has failed to improve
        # for 'patience' consecutive epochs.
        #
        # The best checkpoint remains available even if
        # the final epoch performs worse.
        #
        # ====================================================

        if no_improvement >= patience

            println("\nEarly stopping triggered.")
            println("Best epoch: ", best_epoch)

            break
        end
    end


    # ========================================================
    # 15. FINAL TRAINING SUMMARY
    # ========================================================

    println("\n================================")
    println("FULL TRAINING COMPLETE")
    println("================================")

    println("Best epoch: ", best_epoch)

    @printf(
        "Best validation loss: %.4f\n",
        best_val_loss
    )

    println("\nBest model: ", best_path)
    println("Resume checkpoint: ", resume_path)
    println("Training history: ", history_path)
end


# ============================================================
# RUN TRAINING
# ============================================================

main()


# ============================================================
# INSPECT THE BEST SAVED MODEL
# ============================================================
#
# The best checkpoint contains:
#   - Learned transformer weights
#   - Best epoch
#   - Validation loss
#   - Validation accuracy
#   - Embedding and FFN dimensions
#
# ============================================================

best = deserialize(
    "checkpoints/board_transformer_full_best.jls"
)

println("\n================================")
println("BEST MODEL SUMMARY")
println("================================")

println("Best epoch: ", best.epoch)
println("Validation loss: ", best.val_loss)
println("Validation accuracy: ", 100 * best.val_accuracy, "%")
println("Number of weight matrices: ", length(best.weights.components))
