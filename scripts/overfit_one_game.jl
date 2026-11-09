# overfit_one_game.jl
using HomeworkAD
using Random
using Printf
using Statistics


rng = MersenneTwister(42)

# --------------------------------------------------
# Model configuration
# --------------------------------------------------

d = 16
d_ff = 32

weights = Flatten(
    0.1 .* randn(rng, 66, d),
    0.1 .* randn(rng, d, d),
    0.1 .* randn(rng, d, d),
    0.1 .* randn(rng, d, d),
    0.1 .* randn(rng, d, d_ff),
    0.1 .* randn(rng, d_ff, d),
    0.1 .* randn(rng, d, 65)
)

tokens = [66, 20, 19, 27, 35]

# --------------------------------------------------
# Training configuration
# --------------------------------------------------

learning_rate = 0.01
epochs = 300

loss_function(w) =
    HomeworkAD.next_token_loss(w, tokens)

initial_loss = loss_function(weights)

@printf("Initial loss: %.6f\n", initial_loss)

# --------------------------------------------------
# Gradient descent
# --------------------------------------------------

for epoch in 1:epochs

    grads = HomeworkAD.gradient(
        loss_function,
        weights
    )

    for k in eachindex(weights.components)
        weights.components[k] .-=
            learning_rate .* grads.components[k]
    end

    if epoch == 1 || epoch % 25 == 0

        loss = loss_function(weights)

        @printf(
            "Epoch %3d | Loss: %.6f\n",
            epoch,
            loss
        )

    end
end

final_loss = loss_function(weights)

@printf("\nFinal loss: %.6f\n", final_loss)

@assert final_loss < initial_loss

# Testing whether the model predicts the four training targets correctly

logits = HomeworkAD.reversi_transformer(
    tokens[1:end-1],
    weights
)

predictions = [
    argmax(logits[i, :])
    for i in 1:size(logits, 1)
]

targets = tokens[2:end]

println("Predictions: ", predictions)
println("Targets:     ", targets)

accuracy = mean(predictions .== targets)
println("Training accuracy: ", accuracy)

