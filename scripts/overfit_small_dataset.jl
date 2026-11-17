# overfit_small_dataset.jl
using HomeworkAD
using Random
using Serialization
using Printf
using Statistics

# ============================================================
# OVERFIT BOARD-STATE TRANSFORMER
#
# Purpose:
# Verify that the new Transformer can learn a very small
# dataset before training on all WTHOR positions.
# ============================================================

function main()

    # --------------------------------------------------------
    # 1. Configuration
    # --------------------------------------------------------

    rng = MersenneTwister(42)

    d = 16
    d_ff = 32

    learning_rate = 0.001
    epochs = 400
    batch_size = 8

    # --------------------------------------------------------
    # 2. Load board-state dataset
    # --------------------------------------------------------

    all_examples = deserialize(
        "data/processed/train_board.jls"
    )

    # Select 8 unique board states to avoid duplicate inputs
    # with potentially different target moves.
    small_data = NamedTuple[]
    seen = Dict{Any,Int}()

    for ex in all_examples

        key = (
            Tuple(Tuple(row) for row in ex.board),
            ex.current_player
        )

        if !haskey(seen, key)
            seen[key] = ex.target
            push!(small_data, ex)
        end

        length(small_data) == 8 && break
    end

    @assert length(small_data) == 8

    println("Training positions: ", length(small_data))
    println("Targets: ", [ex.target for ex in small_data])

    # --------------------------------------------------------
    # 3. Initialize board-state Transformer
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

    # --------------------------------------------------------
    # 4. Adam optimizer state
    # --------------------------------------------------------

    m = zero(weights)
    v = zero(weights)

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    step = 0

    # --------------------------------------------------------
    # 5. Evaluation helpers
    # --------------------------------------------------------

    function average_loss(w, examples)
        return mean(
            HomeworkAD.board_state_loss(w, ex)
            for ex in examples
        )
    end

    
    function accuracy(w, examples)

        correct = 0

        for ex in examples

            logits = HomeworkAD.board_transformer(
            ex.board,
            ex.current_player,
            w
            )

            scores = vec(logits)

            # Only consider legal moves
            legal_tokens = ex.legal_tokens

            # Find highest-scoring legal move
            best_index = argmax(scores[legal_tokens])

            prediction = legal_tokens[best_index]

            correct += (prediction == ex.target)
        end

        return correct / length(examples)
    end


    # --------------------------------------------------------
    # 6. Initial evaluation
    # --------------------------------------------------------

    initial_loss = average_loss(weights, small_data)
    initial_accuracy = accuracy(weights, small_data)

    @printf(
        "Epoch 0 | Loss: %.4f | Accuracy: %.2f%%\n",
        initial_loss,
        100 * initial_accuracy
    )

    # --------------------------------------------------------
    # 7. Training loop
    # --------------------------------------------------------

    for epoch in 1:epochs

        shuffle!(rng, small_data)

        for start_idx in 1:batch_size:length(small_data)

            end_idx = min(
                start_idx + batch_size - 1,
                length(small_data)
            )

            batch = small_data[start_idx:end_idx]

            batch_grad = zero(weights)

            for ex in batch

                loss_fn(w) =
                    HomeworkAD.board_state_loss(w, ex)

                grad = HomeworkAD.gradient(
                    loss_fn,
                    weights
                )

                for k in eachindex(weights.components)
                    batch_grad.components[k] .+=
                        grad.components[k] ./ length(batch)
                end
            end

            # Adam update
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
        end

        # ----------------------------------------------------
        # 8. Evaluate current model
        # ----------------------------------------------------

        if epoch == 1 || epoch % 10 == 0

            train_loss = average_loss(weights, small_data)
            train_accuracy = accuracy(weights, small_data)

            @printf(
                "Epoch %3d | Loss: %.4f | Accuracy: %.2f%%\n",
                epoch,
                train_loss,
                100 * train_accuracy
            )
        end
    end

    # --------------------------------------------------------
    # 9. Final results
    # --------------------------------------------------------

    final_loss = average_loss(weights, small_data)
    final_accuracy = accuracy(weights, small_data)
    if final_accuracy < 0.99
        @warn "Transformer did not memorize the 8 training positions."
    end

    println("\n================================")
    println("OVERFITTING EXPERIMENT COMPLETE")
    println("================================")

    @printf("Initial loss: %.4f\n", initial_loss)
    @printf("Final loss: %.4f\n", final_loss)

    @printf(
        "Initial accuracy: %.2f%%\n",
        100 * initial_accuracy
    )

    @printf(
        "Final accuracy: %.2f%%\n",
        100 * final_accuracy
    )
end

main()

