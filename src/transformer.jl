
# ============================================================
# TRANSFORMER MODELS FOR REVERSI
#
# 1. Move-history Transformer (original model)
# 2. Board-state Transformer (new model)
#
# Both models use HomeworkAD's vectorized automatic
# differentiation.
# ============================================================


# ============================================================
# 1. ATTENTION MECHANISMS
# ============================================================

# Causal attention for the original move-history model
function causal_attention(X, W_Q, W_K, W_V)

    Q = X * W_Q
    K = X * W_K
    V = X * W_V

    d = size(W_Q isa VectNode ? W_Q.value : W_Q, 2)

    scores = (Q * K') ./ sqrt(d)

    n_tokens = size(X, 1)

    mask = [
        j > i ? -1.0e9 : 0.0
        for i in 1:n_tokens, j in 1:n_tokens
    ]

    P = softmax_rows(scores .+ mask)

    return P * V
end


# Bidirectional attention for board-state prediction
#
# All board squares are known simultaneously, so no
# causal mask is required.
function board_attention(X, W_Q, W_K, W_V)

    Q = X * W_Q
    K = X * W_K
    V = X * W_V

    d = size(W_Q isa VectNode ? W_Q.value : W_Q, 2)

    scores = (Q * K') ./ sqrt(d)

    P = softmax_rows(scores)

    return P * V
end


# ============================================================
# 2. FEED-FORWARD NETWORK
# ============================================================

function feed_forward(X, W1, W2)

    H = tanh.(X * W1)

    return H * W2
end


# ============================================================
# 3. TRANSFORMER BLOCKS
# ============================================================

# Original causal Transformer block
function transformer_block(X, W_Q, W_K, W_V, W1, W2)

    A = causal_attention(X, W_Q, W_K, W_V)

    H = X + A

    F = feed_forward(H, W1, W2)

    return H + F
end


# Board-state Transformer block
function board_transformer_block(
    X, W_Q, W_K, W_V, W1, W2
)

    A = board_attention(X, W_Q, W_K, W_V)

    H = X + A

    F = feed_forward(H, W1, W2)

    return H + F
end


# ============================================================
# 4. FIXED SINUSOIDAL POSITIONAL ENCODING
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
# 5. ORIGINAL MOVE-HISTORY TOKEN EMBEDDINGS
# ============================================================

function embed_tokens(tokens::Vector{Int}, W_embed)

    T = length(tokens)

    d = size(
        W_embed isa VectNode ? W_embed.value : W_embed,
        2
    )

    vocab_size = 66

    @assert all(t -> 1 <= t <= vocab_size, tokens)

    X = zeros(Float64, T, vocab_size)

    for (i, token) in enumerate(tokens)
        X[i, token] = 1.0
    end

    E = X * W_embed

    P = positional_encoding(T, d)

    return E + P
end


# ============================================================
# 6. ORIGINAL MOVE-HISTORY TRANSFORMER
# ============================================================

function reversi_transformer(
    tokens::Vector{Int},
    w::Flatten
)

    W_embed = w.components[1]
    W_Q     = w.components[2]
    W_K     = w.components[3]
    W_V     = w.components[4]
    W1      = w.components[5]
    W2      = w.components[6]
    W_out   = w.components[7]

    X = embed_tokens(tokens, W_embed)

    H = transformer_block(
        X, W_Q, W_K, W_V, W1, W2
    )

    return H * W_out
end


# ============================================================
# 7. ORIGINAL NEXT-TOKEN LOSS
# ============================================================

function next_token_loss(
    w::Flatten,
    tokens::Vector{Int}
)

    @assert length(tokens) >= 2

    inputs = tokens[1:end-1]
    targets = tokens[2:end]

    logits = reversi_transformer(inputs, w)

    T = length(targets)

    Y = zeros(Float64, T, 65)

    for (i, token) in enumerate(targets)
        @assert 1 <= token <= 65
        Y[i, token] = 1.0
    end

    # Numerically stable log-sum-exp
    row_max = maximum(logits; dims=2)
    shifted = logits .- row_max

    log_probs = shifted .-
                log.(sum(exp.(shifted); dims=2))

    return -sum(Y .* log_probs) / T
end


# ============================================================
# 8. BOARD-STATE EMBEDDINGS
# ============================================================

# Board values:
#   0  = empty square
#   1  = black piece
#  -1  = white piece
#
# Each square is represented by four features:
#
# [empty, black, white, current_player]
#
# Input shape:  64 × 4
# W_embed:       4 × d
# Output shape: 64 × d

function embed_board(board, current_player, W_embed)

    X = zeros(Float64, 64, 4)

    for row in 1:8
        for col in 1:8

            idx = (row - 1) * 8 + col

            piece = board[row][col]

            if piece == 0
                X[idx, 1] = 1.0
            elseif piece == 1
                X[idx, 2] = 1.0
            elseif piece == -1
                X[idx, 3] = 1.0
            else
                error("Unexpected board value: $piece")
            end

            X[idx, 4] = Float64(current_player)
        end
    end

    d = size(
        W_embed isa VectNode ? W_embed.value : W_embed,
        2
    )

    E = X * W_embed

    P = positional_encoding(64, d)

    return E + P
end


# ============================================================
# 9. BOARD-STATE TRANSFORMER
# ============================================================

# Input:
#   board          = 8×8 Reversi board
#   current_player = player to move
#
# Output:
#   1 × 65 logits
#
# Tokens 1:64 correspond to board positions.
# Token 65 corresponds to pass.


function board_transformer(
    board,
    current_player,
    w::Flatten
)

    W_embed = w.components[1]
    W_Q     = w.components[2]
    W_K     = w.components[3]
    W_V     = w.components[4]
    W1      = w.components[5]
    W2      = w.components[6]
    W_out   = w.components[7]

    X = embed_board(
        board,
        current_player,
        W_embed
    )

    H = board_transformer_block(
        X, W_Q, W_K, W_V, W1, W2
    )

    # 64 × 1
    scores = H * W_out

    # Fixed matrix maps 64 square scores to 65 outputs.
    # The last column is zero, representing pass.
    projection = zeros(Float64, 64, 65)

    for i in 1:64
        projection[i, i] = 1.0
    end

    # 1 × 65
    logits = scores' * projection

    return logits
end



# ============================================================
# 10. BOARD-STATE CROSS-ENTROPY LOSS
# ============================================================

# Supervised example:
#
# (
#     board = ...,
#     current_player = ...,
#     target = ...
# )
#
# target ∈ 1:65
#
# 1:64 = board positions
# 65   = pass

function board_state_loss(
    w::Flatten,
    example
)

    logits = board_transformer(
        example.board,
        example.current_player,
        w
    )

    target = example.target

    @assert 1 <= target <= 65

    Y = zeros(Float64, 1, 65)
    Y[1, target] = 1.0

    # Numerically stable log-sum-exp
    row_max = maximum(logits; dims=2)
    shifted = logits .- row_max

    log_probs = shifted .-
                log.(sum(exp.(shifted); dims=2))

    return -sum(Y .* log_probs)
end


