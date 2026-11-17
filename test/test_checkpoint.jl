# test_checkpoint.jl
using HomeworkAD
using Serialization

matrices = deserialize("models/best_transformer.jls")

weights = Flatten(matrices...)

println("Number of parameter matrices: ", length(weights.components))

tokens = [66, 20, 19, 27]

logits = HomeworkAD.reversi_transformer(tokens, weights)

println("Logits shape: ", size(logits))

@assert size(logits) == (length(tokens), 65)
@assert all(isfinite, logits)

println("Checkpoint loaded successfully!")
