# Copyright (c) 2025 Adeline Colson, Benoît Legat,
# and Sophie Lequeu
# SPDX-License-Identifier: MIT

# Board-state Transformer for Reversi.


# 1. Helpers

_node_value(x::VectNode) = x.value
_node_value(x) = x


# 2. Bidirectional self-attention

function board_attention(X, W_Q, W_K, W_V)

    # X: 64 × d; W_Q, W_K, W_V: d × d
    Q = X * W_Q
    K = X * W_K
    V = X * W_V

    d_k = size(_node_value(W_Q), 2)

    scores = (Q * K') ./ sqrt(d_k)

    # Bidirectional attention does not require a causal mask.
    P = softmax_rows(scores)

    return P * V
end


# 3. Feed-forward network

function feed_forward(X, W1, W2)

    # W1: d × d_ff; W2: d_ff × d
    H = tanh.(X * W1)

    return H * W2
end


# 4. Transformer block

function board_transformer_block(
    X, W_Q, W_K, W_V, W1, W2
)

    A = board_attention(X, W_Q, W_K, W_V)

    # First residual connection.
    H = X + A

    F = feed_forward(H, W1, W2)

    # Second residual connection.
    return H + F
end


# 5. Sinusoidal positional encoding

function positional_encoding(T::Int, d::Int)

    @assert T > 0
    @assert d > 0
    @assert iseven(d)

    P = zeros(Float64, T, d)

    for pos in 0:(T - 1)
        for i in 0:(d ÷ 2 - 1)

            angle = pos / (10000.0 ^ (2i / d))

            P[pos + 1, 2i + 1] = sin(angle)
            P[pos + 1, 2i + 2] = cos(angle)
        end
    end

    return P
end


# 6. Board representation

# Each square has four features:
# [empty, black, white, current_player].
function board_features(board, current_player)

    # Preserve row-major token ordering.
    pieces = if board isa AbstractMatrix
        @assert size(board) == (8, 8)
        vec(permutedims(board))
    else
        @assert length(board) == 8
        @assert all(length(row) == 8 for row in board)
        vcat(board...)
    end

    @assert current_player in (
        Reversi.BLACK,
        Reversi.WHITE
    )

    @assert all(
        p -> p in (Reversi.EMPTY, Reversi.BLACK, Reversi.WHITE),
        pieces
    )

    return hcat(
        Float64.(pieces .== Reversi.EMPTY),
        Float64.(pieces .== Reversi.BLACK),
        Float64.(pieces .== Reversi.WHITE),
        fill(Float64(current_player), 64)
    )
end


# 7. Board embeddings

function embed_board(board, current_player, W_embed)

    X = board_features(board, current_player)

    d = size(_node_value(W_embed), 2)

    E = X * W_embed

    P = positional_encoding(64, d)

    return E + P
end


# 8. Board-state Transformer

# Weight dimensions:
# W_embed: 4 × d
# W_Q, W_K, W_V: d × d
# W1: d × d_ff
# W2: d_ff × d
# W_out: d × 1

function board_transformer(
    board,
    current_player,
    w::Flatten
)
    @assert length(w.components) == 7

    W_embed, W_Q, W_K, W_V, W1, W2, W_out =
        w.components

    X = embed_board(board, current_player, W_embed)

    H = board_transformer_block(
        X, W_Q, W_K, W_V, W1, W2
    )

    # Output: 64 × 1 logits.
    return H * W_out
end


# 9. Legal-move mask

# Suppress illegal moves using a large negative score.
function legal_move_mask(legal_tokens)

    @assert !isempty(legal_tokens)
    @assert all(t -> 1 <= t <= 64, legal_tokens)

    mask = fill(-1.0e9, 64, 1)

    for token in legal_tokens
        mask[token, 1] = 0.0
    end

    return mask
end


# 10. Board-state cross-entropy loss

function board_state_loss(
    w::Flatten,
    example
)

    target = example.target

    @assert 1 <= target <= 64
    @assert target in example.legal_tokens

    logits = board_transformer(
        example.board,
        example.current_player,
        w
    )

    mask = legal_move_mask(example.legal_tokens)

    masked_logits = logits .+ mask

    # Numerically stable log-softmax.
    max_logit = maximum(_node_value(masked_logits))

    shifted = masked_logits .- max_logit

    log_probs = shifted .-
        log.(sum(exp.(shifted)))

    Y = zeros(Float64, 64, 1)
    Y[target, 1] = 1.0

    return -sum(Y .* log_probs)
end


# 11. Move selection

function board_select_move(
    board,
    current_player,
    weights::Flatten,
    legal_moves
)
    isempty(legal_moves) && return nothing

    scores = vec(
        board_transformer(board, current_player, weights)
    )

    legal_tokens = position_to_token.(legal_moves)

    return legal_moves[argmax(scores[legal_tokens])]
end