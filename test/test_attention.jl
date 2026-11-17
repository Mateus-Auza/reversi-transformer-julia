using HomeworkAD
using Test
using Random
using LinearAlgebra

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

    using_linear_algebra = nothing  # No extra import needed

    X = [1.0 2.0 3.0;
         4.0 5.0 6.0]

    U = [0.2 -0.3 0.7;
         0.4  0.1 -0.5]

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



@testset "Causal attention gradients" begin

    rng = MersenneTwister(42)

    # 4 tokens, embedding dimension 3
    X = randn(rng, 4, 3)

    W_Q = randn(rng, 3, 3)
    W_K = randn(rng, 3, 3)
    W_V = randn(rng, 3, 3)

    weights = Flatten(W_Q, W_K, W_V)

    U = randn(rng, 4, 3)

    function attention_loss(w)
        Y = HomeworkAD.causal_attention(
            X,
            w.components[1],
            w.components[2],
            w.components[3]
        )

        return sum(Y .* U)
    end

    # Gradient using HomeworkAD
    g = HomeworkAD.gradient(attention_loss, weights)

    # Gradient using finite differences
    h = 1e-6

    for k in 1:3

        numerical = similar(weights.components[k])

        for idx in eachindex(weights.components[k])

            w_plus = deepcopy(weights)
            w_minus = deepcopy(weights)

            w_plus.components[k][idx] += h
            w_minus.components[k][idx] -= h

            numerical[idx] = (
                attention_loss(w_plus) -
                attention_loss(w_minus)
            ) / (2h)
        end

        @test isapprox(
            g.components[k],
            numerical;
            rtol=1e-4,
            atol=1e-6
        )

    end

    println("Causal attention gradients passed!")

end



@testset "Transformer block gradients" begin
    rng = MersenneTwister(42)

    X = randn(rng, 4, 3)

    weights = Flatten(
        randn(rng, 3, 3), # W_Q
        randn(rng, 3, 3), # W_K
        randn(rng, 3, 3), # W_V
        randn(rng, 3, 6), # W1
        randn(rng, 6, 3)  # W2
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



@testset "Positional encoding and embeddings" begin

    rng = MersenneTwister(42)

    tokens = [66, 20, 19, 27]

    d = 8

    W_embed = randn(rng, 66, d)

    P = HomeworkAD.positional_encoding(
        length(tokens), d
    )

    @test size(P) == (4, d)

    # First position: sin(0)=0, cos(0)=1
    @test P[1, 1:2] == [0.0, 1.0]

    H = HomeworkAD.embed_tokens(tokens, W_embed)

    @test size(H) == (4, d)

    # Verify embedding gradient
    weights = Flatten(W_embed)

    U = randn(rng, 4, d)

    function embedding_loss(w)
        H = HomeworkAD.embed_tokens(
            tokens,
            w.components[1]
        )

        return sum(H .* U)
    end

    g = HomeworkAD.gradient(
        embedding_loss,
        weights
    )

    X = zeros(Float64, length(tokens), 66)

    for (i, token) in enumerate(tokens)
        X[i, token] = 1.0
    end

    expected = X' * U

    @test isapprox(
        g.components[1],
        expected;
        rtol=1e-6,
        atol=1e-8
    )

end





@testset "Complete Reversi Transformer" begin

    rng = MersenneTwister(42)

    d = 8
    d_ff = 16

    weights = Flatten(
        0.1 .* randn(rng, 66, d),      # Embeddings
        0.1 .* randn(rng, d, d),       # W_Q
        0.1 .* randn(rng, d, d),       # W_K
        0.1 .* randn(rng, d, d),       # W_V
        0.1 .* randn(rng, d, d_ff),    # W1
        0.1 .* randn(rng, d_ff, d),    # W2
        0.1 .* randn(rng, d, 65)       # Output head
    )

    tokens = [66, 20, 19, 27]

    logits = HomeworkAD.reversi_transformer(
        tokens, weights
    )

    @test size(logits) == (4, 65)
    @test all(isfinite, logits)

    # Verify gradients through all 7 matrices
    U = randn(rng, 4, 65)

    function model_loss(w)
        Z = HomeworkAD.reversi_transformer(
            tokens, w
        )

        return sum(Z .* U)
    end

    g = HomeworkAD.gradient(model_loss, weights)

    @test length(g.components) == 7

    for k in 1:7
        @test size(g.components[k]) ==
              size(weights.components[k])

        @test all(isfinite, g.components[k])
    end

    println("Complete Transformer test passed!")

end



@testset "Next-token cross-entropy" begin

    rng = MersenneTwister(42)

    d = 8
    d_ff = 16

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

    loss = HomeworkAD.next_token_loss(weights, tokens)

    @test isfinite(loss)
    @test loss > 0

    g = HomeworkAD.gradient(
        w -> HomeworkAD.next_token_loss(w, tokens),
        weights
    )

    @test length(g.components) == 7

    for k in eachindex(g.components)
        @test all(isfinite, g.components[k])
    end

    println("Next-token loss and gradients passed!")

end

