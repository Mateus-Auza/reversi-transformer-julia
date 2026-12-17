using HomeworkAD
using Test
using Random
using LinearAlgebra
using Serialization

@testset "Attention gradient test" begin

    rng = MersenneTwister(42)

    # Input matrix
    X = randn(rng, 4, 3)

    # Projection matrices
    W_Q = randn(rng, 3, 3)
    W_K = randn(rng, 3, 3)

    weights = Flatten(W_Q, W_K)

    # Attention-related scalar objective
    function attention_test(w)
        Q = X * w.components[1]
        K = X * w.components[2]

        S = Q * K'

        return sum(S)
    end

    # Compute gradients with your AD
    g = HomeworkAD.gradient(attention_test, weights)

    @test length(g.components) == 2
    @test size(g.components[1]) == size(W_Q)
    @test size(g.components[2]) == size(W_K)

    # Analytical reference gradients
    ones_S = ones(size(X, 1), size(X, 1))

    expected_Q = X' * (ones_S * (X * W_K))
    expected_K = X' * (ones_S' * (X * W_Q))

    @test isapprox(g.components[1], expected_Q; rtol=1e-6)
    @test isapprox(g.components[2], expected_K; rtol=1e-6)

    println("Attention gradient test passed!")

end


@testset "Row-wise softmax VJP" begin

    using_linear_algebra = nothing  # No extra import needed

    X = [1.0 2.0 3.0;
         4.0 5.0 6.0]

    U = [0.2 -0.3 0.7;
         0.4  0.1 -0.5]

    P = HomeworkAD.softmax_rows(X)

    analytical = P .* (
        U .- sum(U .* P; dims=2)
    )

    h = 1e-6
    numerical = similar(X)

    objective(A) = sum(
        HomeworkAD.softmax_rows(A) .* U
    )

    for i in eachindex(X)
        Xplus = copy(X)
        Xminus = copy(X)

        Xplus[i] += h
        Xminus[i] -= h

        numerical[i] = (
            objective(Xplus) - objective(Xminus)
        ) / (2h)
    end

    @test isapprox(
        analytical,
        numerical;
        rtol=1e-5,
        atol=1e-7
    )

end



@testset "Row-wise softmax with HomeworkAD" begin

    rng = MersenneTwister(42)

    X = randn(rng, 4, 3)
    W = randn(rng, 3, 3)

    weights = Flatten(W)

    U = randn(rng, 4, 3)

    function softmax_loss(w)
        S = X * w.components[1]
        P = HomeworkAD.softmax_rows(S)

        return sum(P .* U)
    end

    # Gradient computed using HomeworkAD
    g = HomeworkAD.gradient(softmax_loss, weights)

    # Analytical gradient
    S = X * W
    P = HomeworkAD.softmax_rows(S)

    dS = P .* (
        U .- sum(U .* P; dims=2)
    )

    expected = X' * dS

    @test isapprox(
        g.components[1],
        expected;
        rtol=1e-6,
        atol=1e-8
    )

    println("HomeworkAD row-wise softmax passed!")

end
"""
@testset "Transformer block gradients" begin
    rng = MersenneTwister(42)

    X = randn(rng, 4, 3)

    weights = Flatten(
        randn(rng, 3, 3), # W_Q
        randn(rng, 3, 3), # W_K
        randn(rng, 3, 3), # W_V
        randn(rng, 3, 6), # W1
        randn(rng, 6, 3)  # W2
    )

    U = randn(rng, 4, 3)

    function block_loss(w)
        Y = HomeworkAD.transformer_block(
            X,
            w.components[1],
            w.components[2],
            w.components[3],
            w.components[4],
            w.components[5]
        )

        return sum(Y .* U)
    end

    g = HomeworkAD.gradient(block_loss, weights)

    h = 1e-6

    for k in eachindex(weights.components)
        numerical = similar(weights.components[k])

        for idx in eachindex(weights.components[k])
            w_plus = deepcopy(weights)
            w_minus = deepcopy(weights)

            w_plus.components[k][idx] += h
            w_minus.components[k][idx] -= h

            numerical[idx] = (
                block_loss(w_plus) - block_loss(w_minus)
            ) / (2h)
        end

        @test isapprox(
            g.components[k],
            numerical;
            rtol=1e-4,
            atol=1e-6
        )
    end

    println("Transformer block gradients passed!")
end
"""


@testset "Positional encoding and board embeddings" begin

    rng = MersenneTwister(42)

    n_positions = 64
    d = 8

    # Positional encoding
    P = HomeworkAD.positional_encoding(n_positions, d)

    @test size(P) == (64, d)
    @test P[1, 1:2] == [0.0, 1.0]

    # Four input features per board position
    X = randn(rng, 64, 4)

    # Embedding projection: 4 -> d
    W_embed = randn(rng, 4, d)

    weights = Flatten(W_embed)

    U = randn(rng, 64, d)

    function embedding_loss(w)
        H = X * w.components[1]
        return sum(H .* U)
    end

    # Automatic differentiation
    g = HomeworkAD.gradient(embedding_loss, weights)

    # Analytical gradient
    expected = X' * U

    @test size(g.components[1]) == (4, d)

    @test isapprox(
        g.components[1],
        expected;
        rtol=1e-6,
        atol=1e-8
    )

end

@testset "Complete board-state Reversi transformer" begin
    checkpoint_path = joinpath(
        @__DIR__, "..", "checkpoints", "board_transformer_full_best.jls"
    )

    @test isfile(checkpoint_path)

    if isfile(checkpoint_path)
        checkpoint = deserialize(checkpoint_path)
        weights = checkpoint.weights

        board = zeros(Float32, 8, 8)
        current_player = 1

        logits = HomeworkAD.board_transformer(
            board,
            current_player,
            weights
        )

        @test length(logits) == 64
        @test all(isfinite, logits)
    end
end




