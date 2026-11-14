
using HomeworkAD
using Random
using Serialization
using Printf
using Statistics

# ============================================================
# FULL BOARD-STATE TRANSFORMER TRAINING
# ============================================================

function main()

    # --------------------------------------------------------
    # 1. Configuration
    # --------------------------------------------------------

    rng = MersenneTwister(42)

    d = 16
    d_ff = 32

    learning_rate = 0.001
    epochs = 20
    batch_size = 8
    patience = 5

    # Use all available positions
    n_train = 135120
    n_val = 33850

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

    # --------------------------------------------------------
    # 2. Load data
    # --------------------------------------------------------

    println("Loading datasets...")

    all_train = deserialize(
        "data/processed/train_board.jls"
    )

    all_val = deserialize(
        "data/processed/val_board.jls"
    )

    train_data = all_train[1:min(n_train, length(all_train))]
    val_data = all_val[1:min(n_val, length(all_val))]

    @assert !isempty(train_data)
    @assert !isempty(val_data)

    println("Training positions: ", length(train_data))
    println("Validation positions: ", length(val_data))

    # --------------------------------------------------------
    # 3. Initialize model and Adam
    # --------------------------------------------------------

    weights = Flatten(
        0.1 .* randn(rng, 4, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d_ff),
        0.1 .* randn(rng, d_ff, d),
        0.1 .* randn(rng, d, 1)
    )

    m = zero(weights)
    v = zero(weights)

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    step = 0
    start_epoch = 1

    best_val_loss = Inf
    best_epoch = 0
    no_improvement = 0

    # Store dataset indices, not shuffled data
    train_order = collect(eachindex(train_data))

    history = NamedTuple[]

    # --------------------------------------------------------
    # 4. Resume from checkpoint
    # --------------------------------------------------------

    if isfile(resume_path)

        println("\nResume checkpoint found.")

        checkpoint = deserialize(resume_path)

        weights = checkpoint.weights
        m = checkpoint.m
        v = checkpoint.v

        step = checkpoint.step
        rng = checkpoint.rng

        train_order = checkpoint.train_order

        best_val_loss = checkpoint.best_val_loss
        best_epoch = checkpoint.best_epoch
        no_improvement = checkpoint.no_improvement

        history = checkpoint.history

        start_epoch = checkpoint.epoch + 1

        @assert length(train_order) == length(train_data)
        @assert checkpoint.batch_size == batch_size
        @assert checkpoint.learning_rate == learning_rate
        @assert checkpoint.patience == patience

        println("Resuming from epoch ", start_epoch)

    else

        println("\nStarting new training run.")

    end

    # --------------------------------------------------------
    # 5. Evaluation function
    # --------------------------------------------------------

    function evaluate(w, examples)

        total_loss = 0.0
        correct = 0

        for ex in examples

            total_loss += HomeworkAD.board_state_loss(
                w, ex
            )

            logits = HomeworkAD.board_transformer(
                ex.board,
                ex.current_player,
                w
            )

            scores = vec(logits)
            legal_tokens = ex.legal_tokens

            best_index = argmax(scores[legal_tokens])
            prediction = legal_tokens[best_index]

            correct += (prediction == ex.target)
        end

        return (
            loss = total_loss / length(examples),
            accuracy = correct / length(examples)
        )
    end

    # --------------------------------------------------------
    # 6. Random baseline
    # --------------------------------------------------------

    random_accuracy = mean(
        1.0 / length(ex.legal_tokens)
        for ex in val_data
    )

    @printf(
        "\nRandom legal-move baseline: %.2f%%\n",
        100 * random_accuracy
    )

    # --------------------------------------------------------
    # 7. Save training history
    # --------------------------------------------------------

    function save_history()

        open(history_path, "w") do io

            println(
                io,
                "epoch,train_loss,train_accuracy," *
                "val_loss,val_accuracy,seconds"
            )

            for h in history

                @printf(
                    io,
                    "%d,%.8f,%.8f,%.8f,%.8f,%.3f\n",
                    h.epoch,
                    h.train_loss,
                    h.train_accuracy,
                    h.val_loss,
                    h.val_accuracy,
                    h.seconds
                )
            end
        end
    end

    # --------------------------------------------------------
    # 8. Initial evaluation
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 9. Training loop
    # --------------------------------------------------------

    for epoch in start_epoch:epochs

        println("\nStarting epoch $epoch / $epochs")

        epoch_start = time()

        shuffle!(rng, train_order)

        n_batches = cld(length(train_data), batch_size)

        for batch_idx in 1:n_batches

            start_idx = (batch_idx - 1) * batch_size + 1

            end_idx = min(
                batch_idx * batch_size,
                length(train_data)
            )

            indices = @view train_order[start_idx:end_idx]

            current_batch_size = length(indices)

            batch_grad = zero(weights)

            # ------------------------------------------------
            # Compute mean batch gradient
            # ------------------------------------------------

            for idx in indices

                ex = train_data[idx]

                grad = HomeworkAD.gradient(
                    w -> HomeworkAD.board_state_loss(w, ex),
                    weights
                )

                for k in eachindex(weights.components)

                    batch_grad.components[k] .+=
                        grad.components[k] ./ current_batch_size
                end
            end

            # ------------------------------------------------
            # Adam update
            # ------------------------------------------------

            step += 1

            for k in eachindex(weights.components)

                g = batch_grad.components[k]

                m.components[k] .=
                    beta1 .* m.components[k] .+
                    (1 - beta1) .* g

                v.components[k] .=
                    beta2 .* v.components[k] .+
                    (1 - beta2) .* (g .^ 2)

                m_hat =
                    m.components[k] ./ (1 - beta1^step)

                v_hat =
                    v.components[k] ./ (1 - beta2^step)

                weights.components[k] .-=
                    learning_rate .* m_hat ./
                    (sqrt.(v_hat) .+ epsilon)
            end

            # Progress indicator
            if batch_idx % 2000 == 0 || batch_idx == n_batches

                @printf(
                    "  Batch %d / %d completed\n",
                    batch_idx,
                    n_batches
                )
            end
        end

        # ----------------------------------------------------
        # 10. Evaluate model
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 11. Best model checkpoint
        # ----------------------------------------------------

        if val_metrics.loss < best_val_loss

            best_val_loss = val_metrics.loss
            best_epoch = epoch
            no_improvement = 0

            best_checkpoint = (
                weights = deepcopy(weights),
                epoch = epoch,
                val_loss = val_metrics.loss,
                val_accuracy = val_metrics.accuracy,
                d = d,
                d_ff = d_ff
            )

            # Write to temporary file before replacing
            temp_path = best_path * ".tmp"

            serialize(temp_path, best_checkpoint)
            mv(temp_path, best_path; force=true)

            println("  -> New best model saved")

        else

            no_improvement += 1

            println(
                "  -> No improvement: ",
                no_improvement,
                "/",
                patience
            )
        end

        # ----------------------------------------------------
        # 12. Save resumable checkpoint
        # ----------------------------------------------------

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

        save_history()

        println("  -> Resume checkpoint saved")

        # ----------------------------------------------------
        # 13. Early stopping
        # ----------------------------------------------------

        if no_improvement >= patience

            println("\nEarly stopping triggered.")
            println("Best epoch: ", best_epoch)

            break
        end
    end

    # --------------------------------------------------------
    # 14. Final summary
    # --------------------------------------------------------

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

main()


best = deserialize(
    "checkpoints/board_transformer_full_best.jls"
)

println("Best epoch: ", best.epoch)
println("Validation loss: ", best.val_loss)
println("Validation accuracy: ", 100 * best.val_accuracy, "%")
println("Number of weight matrices: ", length(best.weights.components))

