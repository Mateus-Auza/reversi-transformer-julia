
# Copyright (c) 2025 Adeline Colson, Benoît Legat,
# and Sophie Lequeu
# SPDX-License-Identifier: MIT
#
# ============================================================
# BOARD-STATE TRANSFORMER FOR REVERSI
# ============================================================
#
# Architecture:
#
# Board (8 x 8)
#      |
# 64 square tokens, 4 features per square
#      |
# Linear embedding + positional encoding
#      |
# Bidirectional self-attention
#      |
# Residual connection
#      |
# Feed-forward network (tanh)
#      |
# Residual connection
#      |
# 64 logits (one per square)
#
# No move history is used by this model.
#
# Required HomeworkAD definitions:
#   Flatten
#   VectNode
#   softmax_rows
#
# ============================================================

# ============================================================
# 1. HELPERS
# ============================================================

# Return the numerical value of either an AD node
# or an ordinary Julia value.

_node_value(x::VectNode) = x.value
_node_value(x) = x


# Convert a board position into a token in 1:64.

# ============================================================
# 2. BIDIRECTIONAL SELF-ATTENTION
# ============================================================

function board_attention(X, W_Q, W_K, W_V)

    # X: 64 x d
    # W_Q, W_K, W_V: d x d

    Q = X * W_Q
    K = X * W_K
    V = X * W_V

    d_k = size(_node_value(W_Q), 2)

    # Attention scores: 64 x 64
    scores = (Q * K') ./ sqrt(d_k)

    # Softmax independently over each row.
    # No causal mask is needed.
    P = softmax_rows(scores)

    # Output: 64 x d
    return P * V
end


# ============================================================
# 3. FEED-FORWARD NETWORK
# ============================================================

function feed_forward(X, W1, W2)

    # X: 64 x d
    # W1: d x d_ff
    # W2: d_ff x d

    H = tanh.(X * W1)

    return H * W2
end


# ============================================================
# 4. TRANSFORMER BLOCK
# ============================================================

function board_transformer_block(
    X, W_Q, W_K, W_V, W1, W2
)

    # Self-attention
    A = board_attention(X, W_Q, W_K, W_V)

    # First residual connection
    H = X + A

    # Feed-forward network
    F = feed_forward(H, W1, W2)

    # Second residual connection
    return H + F
end


# ============================================================
# 5. SINUSOIDAL POSITIONAL ENCODING
# ============================================================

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


# ============================================================
# 6. BOARD REPRESENTATION
# ============================================================
#
# Each board square has four features:
#
# [empty, black, white, current_player]
#
# Board values:
#   0  = empty
#   1  = black
#  -1  = white
#
# current_player must be encoded as +1 or -1.
#
# Output:
#   X: 64 x 4
#
# NOTE:
# Reversi.board_to_matrix(game) must produce values
# compatible with the encoding above.
# ============================================================

function board_features(board, current_player)

    X = zeros(Float64, 64, 4)

    # Check board dimensions
    if board isa AbstractMatrix
        @assert size(board) == (8, 8)
    else
        @assert length(board) == 8
        @assert all(length(row) == 8 for row in board)
    end

    # Convert current player into a numeric value.
    player_value = Float64(current_player)

    @assert player_value == 1.0 ||
            player_value == -1.0

    for row in 1:8
        for col in 1:8

            idx = (row - 1) * 8 + col

            # Supports either a Julia matrix or
            # a vector of row vectors.
            piece = if board isa AbstractMatrix
                board[row, col]
            else
                board[row][col]
            end

            if piece == 0
                X[idx, 1] = 1.0

            elseif piece == 1
                X[idx, 2] = 1.0

            elseif piece == -1
                X[idx, 3] = 1.0

            else
                error("Unexpected board value: $piece")
            end

            X[idx, 4] = player_value
        end
    end

    return X
end


# ============================================================
# 7. BOARD EMBEDDINGS
# ============================================================
#
# X:       64 x 4
# W_embed:  4 x d
# E:       64 x d
# P:       64 x d
#
# Output:  64 x d
# ============================================================

function embed_board(board, current_player, W_embed)

    X = board_features(board, current_player)

    d = size(_node_value(W_embed), 2)

    E = X * W_embed

    P = positional_encoding(64, d)

    return E + P
end


# ============================================================
# 8. BOARD-STATE TRANSFORMER
# ============================================================
#
# Input:
#   board          = current Reversi board
#   current_player = player to move
#   w              = Flatten of seven weight matrices
#
# Weights:
#
#   1. W_embed : 4 x d
#   2. W_Q     : d x d
#   3. W_K     : d x d
#   4. W_V     : d x d
#   5. W1      : d x d_ff
#   6. W2      : d_ff x d
#   7. W_out   : d x 1
#
# Output:
#   64 x 1 logits
#
# One score per board square.
# ============================================================

function board_transformer(
    board,
    current_player,
    w::Flatten
)

    @assert length(w.components) == 7

    W_embed = w.components[1]
    W_Q     = w.components[2]
    W_K     = w.components[3]
    W_V     = w.components[4]
    W1      = w.components[5]
    W2      = w.components[6]
    W_out   = w.components[7]

    # Board embedding
    X = embed_board(
        board,
        current_player,
        W_embed
    )

    # Transformer block
    H = board_transformer_block(
        X, W_Q, W_K, W_V, W1, W2
    )

    # Output: 64 x 1
    return H * W_out
end


# ============================================================
# 9. LEGAL-MOVE MASK
# ============================================================
#
# legal_tokens contains the positions of legal moves,
# represented by integers in 1:64.
#
# Illegal moves receive a large negative score.
#
# The mask is constant and is not differentiated.
# ============================================================

function legal_move_mask(legal_tokens)

    @assert !isempty(legal_tokens)
    @assert all(t -> 1 <= t <= 64, legal_tokens)

    mask = fill(-1.0e9, 64, 1)

    for token in legal_tokens
        mask[token, 1] = 0.0
    end

    return mask
end


# ============================================================
# 10. BOARD-STATE CROSS-ENTROPY LOSS
# ============================================================
#
# Expected example:
#
# (
#     board = ...,
#     current_player = ...,
#     target = ...,
#     legal_tokens = ...
# )
#
# target must be in 1:64.
#
# Forced-pass examples are excluded from this loss.
#
# The loss is computed over legal moves only.
# ============================================================

function board_state_loss(
    w::Flatten,
    example
)

    target = example.target

    @assert 1 <= target <= 64
    @assert target in example.legal_tokens

    # Forward pass
    logits = board_transformer(
        example.board,
        example.current_player,
        w
    )

    # Apply legal-move mask
    mask = legal_move_mask(example.legal_tokens)

    masked_logits = logits .+ mask

    # Numerically stable log-softmax
    max_logit = maximum(_node_value(masked_logits))

    shifted = masked_logits .- max_logit

    log_probs = shifted .-
        log.(sum(exp.(shifted)))

    # One-hot target
    Y = zeros(Float64, 64, 1)
    Y[target, 1] = 1.0

    # Negative log-likelihood
    return -sum(Y .* log_probs)
end


# ============================================================
# 11. MOVE SELECTION
# ============================================================
#
# Select the highest-scoring legal move.
#
# This function uses ordinary numerical weights,
# not AD nodes.
#
# Forced passes are handled by returning nothing.
# ============================================================

function board_select_move(
    board,
    current_player,
    weights::Flatten,
    legal_moves
)

    isempty(legal_moves) && return nothing

    logits = board_transformer(
        board,
        current_player,
        weights
    )

    scores = vec(_node_value(logits))

    legal_tokens = [
        position_to_token(move)
        for move in legal_moves
    ]

    best_index = argmax(scores[legal_tokens])

    return legal_moves[best_index]
end
