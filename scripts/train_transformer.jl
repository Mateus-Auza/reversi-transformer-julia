# Train_transformer.jl
using HomeworkAD
using Random
using Serialization
using Printf
using Statistics

# ============================================================
# 1. Configuration
# ============================================================

rng = MersenneTwister(42)

d = 16
d_ff = 32

learning_rate = 0.001
batch_size = 8
epochs = 10

# ============================================================
# 2. Load prepared games
# ============================================================

train_games = deserialize(
    "data/processed/train_games.jls"
)

val_games = deserialize(
    "data/processed/val_games.jls"
)


train_games = train_games
val_games = val_games

println("Training games: ", length(train_games))
println("Validation games: ", length(val_games))

# ============================================================
# 3. Initialize Transformer
# ============================================================

weights = Flatten(
    0.1 .* randn(rng, 66, d),
    0.1 .* randn(rng, d, d),
    0.1 .* randn(rng, d, d),
    0.1 .* randn(rng, d, d),
    0.1 .* randn(rng, d, d_ff),
    0.1 .* randn(rng, d_ff, d),
    0.1 .* randn(rng, d, 65)
)

# ============================================================
# 4. Adam optimizer state
# ============================================================

m = zero(weights)
v = zero(weights)

beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8

step = 0

#-------
# Proper baseline before any parameter updates
#----
initial_train_loss = mean(
    HomeworkAD.next_token_loss(weights, game)
    for game in train_games
)

initial_val_loss = mean(
    HomeworkAD.next_token_loss(weights, game)
    for game in val_games
)

@printf(
    "Epoch 0 | Train loss: %.4f | Val loss: %.4f\n",
    initial_train_loss,
    initial_val_loss
)

# ============================================================
# 5. Training
# ============================================================

start_time = time()
best_val_loss = Inf

for epoch in 1:epochs

    shuffle!(rng, train_games)

    epoch_losses = Float64[]

    for start_idx in 1:batch_size:length(train_games)

        end_idx = min(
            start_idx + batch_size - 1,
            length(train_games)
        )

        batch = train_games[start_idx:end_idx]

        batch_grad = zero(weights)

        for game in batch

            loss_fn(w) =
                HomeworkAD.next_token_loss(w, game)

            loss = loss_fn(weights)
            grad = HomeworkAD.gradient(
                loss_fn,
                weights
            )

            push!(epoch_losses, loss)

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

    train_loss = mean(epoch_losses)

    val_loss = mean(
        HomeworkAD.next_token_loss(weights, game)
        for game in val_games
    )
    # Save the best validation model
    if val_loss < best_val_loss
        best_val_loss = val_loss

        mkpath("models")

        serialize(
            "models/best_transformer.jls",
            [copy(W) for W in weights.components]
        )
    

        @printf("  New best model saved (%.4f)\n", val_loss)
    end

    @printf(
        "Epoch %d | Train loss: %.4f | Val loss: %.4f\n",
        epoch,
        train_loss,
        val_loss
    )
end

elapsed = time() - start_time

@printf(
    "Total training time: %.2f seconds\n",
    elapsed
)

# ============================================================
# 6. Evaluate final model accuracy on validation set
# ============================================================

function evaluate_accuracy(weights, games)
    correct = 0
    total = 0

    for game in games
        inputs = game[1:end-1]
        targets = game[2:end]

        logits = HomeworkAD.reversi_transformer(inputs, weights)

        for i in eachindex(targets)
            prediction = argmax(logits[i, :])
            correct += (prediction == targets[i])
            total += 1
        end
    end

    return correct / total
end

accuracy = evaluate_accuracy(weights, val_games)

@printf("Validation accuracy: %.2f%%\n", 100 * accuracy)


