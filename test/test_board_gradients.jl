using HomeworkAD
using Reversi
using Random
using LinearAlgebra
using Test

@testset "Board transformer gradient" begin

    rng = MersenneTwister(42)

    d = 16
    d_ff = 32

    weights = HomeworkAD.Flatten(
        0.1 .* randn(rng, 4, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d_ff),
        0.1 .* randn(rng, d_ff, d),
        0.1 .* randn(rng, d, 1)
    )

    game = Reversi.ReversiGame()
    legal_moves = Reversi.valid_moves(game)

    @test !isempty(legal_moves)

    legal_tokens = [
        (move.row - 1) * 8 + move.col
        for move in legal_moves
    ]

    example = (
        board = Reversi.board_to_matrix(
            game;
            flip_for_current=true
        ),
        current_player = game.current_player,
        target = first(legal_tokens),
        legal_tokens = legal_tokens
    )

    loss_fn(w) = HomeworkAD.board_state_loss(w, example)

    initial_loss = loss_fn(weights)

    @test isfinite(initial_loss)

    println("Initial loss: ", initial_loss)

    # Automatic differentiation
    grads = HomeworkAD.gradient(loss_fn, weights)

    @test length(grads.components) ==
          length(weights.components)

    println("\nGradient diagnostics:")

    for (i, G) in enumerate(grads.components)

        println(
            "Parameter $i: " *
            "shape=$(size(G)), " *
            "norm=$(norm(G))"
        )

        @test size(G) == size(weights.components[i])
        @test all(isfinite, G)
    end

    # Numerical gradient verification
    epsilon = 1e-5

    println("\nFinite-difference checks:")

    for i in eachindex(weights.components)

        W = weights.components[i]
        G = grads.components[i]

        # Three representative parameter entries
        positions = unique([
            CartesianIndex(1, 1),
            CartesianIndex(
                cld(size(W, 1), 2),
                cld(size(W, 2), 2)
            ),
            CartesianIndex(size(W, 1), size(W, 2))
        ])

        for idx in positions

            original = W[idx]

            loss_plus, loss_minus = try
                W[idx] = original + epsilon
                lp = loss_fn(weights)

                W[idx] = original - epsilon
                lm = loss_fn(weights)

                (lp, lm)
            finally
                W[idx] = original
            end

            numerical =
                (loss_plus - loss_minus) / (2 * epsilon)

            automatic = G[idx]

            relative_error =
                abs(automatic - numerical) /
                max(
                    abs(automatic),
                    abs(numerical),
                    1e-8
                )

            println(
                "Matrix $i, index $idx: " *
                "AD=$automatic, " *
                "FD=$numerical, " *
                "relative error=$relative_error"
            )

            @test isfinite(numerical)

            @test isapprox(
                automatic,
                numerical;
                rtol=1e-3,
                atol=1e-5
            )
        end
    end
end
#test_checkpoint.jl 


using HomeworkAD
using Serialization
using Test

@testset "Board transformer checkpoint" begin

    checkpoint_path = joinpath(
        @__DIR__, "..", "checkpoints",
        "board_transformer_best.jls"
    )

    @test isfile(checkpoint_path)

    if isfile(checkpoint_path)
        checkpoint = deserialize(checkpoint_path)

        # Check checkpoint metadata
        @test hasproperty(checkpoint, :weights)
        @test hasproperty(checkpoint, :epoch)
        @test hasproperty(checkpoint, :val_loss)
        @test hasproperty(checkpoint, :val_accuracy)

        @test checkpoint.weights isa HomeworkAD.Flatten
        @test length(checkpoint.weights.components) == 7

        # Check parameter dimensions
        expected_shapes = [
            (4, 16),
            (16, 16),
            (16, 16),
            (16, 16),
            (16, 32),
            (32, 16),
            (16, 1)
        ]

        @test size.(checkpoint.weights.components) == expected_shapes

        # Load using the actual player interface
        player = HomeworkAD.load_transformer_player(checkpoint_path)

        @test player isa HomeworkAD.TransformerPlayer

        # Verify that the loader preserves all weights
        for k in eachindex(checkpoint.weights.components)
            @test player.weights.components[k] ==
                  checkpoint.weights.components[k]
        end

        # Verify checkpoint metadata
        @test checkpoint.epoch >= 1
        @test isfinite(checkpoint.val_loss)
        @test 0 <= checkpoint.val_accuracy <= 1

        println("Checkpoint loaded and verified!")
    end
end

