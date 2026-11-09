# test_board_gradient.jl
using HomeworkAD
using Reversi
using Random
using LinearAlgebra

function main()

    rng = MersenneTwister(42)

    d = 16
    d_ff = 32

    weights = Flatten(
        0.1 .* randn(rng, 4, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d_ff),
        0.1 .* randn(rng, d_ff, d),
        0.1 .* randn(rng, d, 1)
    )

    game = Reversi.ReversiGame()

    game = Reversi.ReversiGame()

    legal_moves = Reversi.valid_moves(game)

    legal_tokens = [
    (move.row - 1) * 8 + move.col
    for move in legal_moves
    ]

    example = (
    board = Reversi.board_to_matrix(game),
    current_player = game.current_player,
    target = first(legal_tokens),
    legal_tokens = legal_tokens
    )

    loss_fn(w) = HomeworkAD.board_state_loss(w, example)

    println("Initial loss: ", loss_fn(weights))

    grads = HomeworkAD.gradient(loss_fn, weights)

    println("\nGradient diagnostics:")

    for (i, G) in enumerate(grads.components)
        println(
            "Parameter $i: shape=$(size(G)), " *
            "norm=$(norm(G)), finite=$(all(isfinite, G))"
        )

        @assert size(G) == size(weights.components[i])
        @assert all(isfinite, G)
    end

    # Finite-difference checks for all seven matrices
    epsilon = 1e-5

    println("\nFinite-difference checks:")

    for i in eachindex(weights.components)

        W = weights.components[i]
        G = grads.components[i]

        row = min(2, size(W, 1))
        col = min(3, size(W, 2))

        original = W[row, col]

        W[row, col] = original + epsilon
        loss_plus = loss_fn(weights)

        W[row, col] = original - epsilon
        loss_minus = loss_fn(weights)

        W[row, col] = original

        numerical = (loss_plus - loss_minus) / (2 * epsilon)
        automatic = G[row, col]

        println(
            "Parameter $i: AD=$automatic, " *
            "numerical=$numerical"
        )

        @assert isapprox(
            automatic,
            numerical;
            rtol=1e-3,
            atol=1e-5
        )
    end

    println("\nAll gradient checks passed!")
end

main()


