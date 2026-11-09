# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT
# Reversi.jl


import Reversi
import SafeTensors

# This player is a placeholder to show you
# 1) the API to implement to be usable in the tournament
# 2) how to deserialize weights with SafeTensors.jl
# Replace it by your own player using a transformer during Part 2 of the project!

"""
    Player(square_weights)

A small Reversi model that assigns a learned score to each square and selects
the legal move with the largest score.
"""
struct Player{M<:AbstractMatrix} <: Reversi.Player
    square_weights::M

    function Player(square_weights::M) where {M<:AbstractMatrix}
        size(square_weights) == (8, 8) ||
            throw(DimensionMismatch("square weights must have size (8, 8)"))
        return new{M}(square_weights)
    end
end

function Reversi.get_move(player::Player, game::Reversi.ReversiGame)
    moves = Reversi.valid_moves(game)
    isempty(moves) && return nothing
    return argmax(move -> player.square_weights[move.row, move.col], moves)
end

"""Load a `Player` from a SafeTensors checkpoint."""
function load_positional_player(path)
    tensors = SafeTensors.deserialize(path)
    haskey(tensors, "square_weights") ||
        throw(ArgumentError("checkpoint does not contain `square_weights`"))
    return Player(tensors["square_weights"])
end


"""
Convert a Reversi board position to a token ID.
"""
function position_to_token(move)
    return (move.row - 1) * 8 + move.col
end

"""
Select the highest-scoring legal move using the Transformer.
"""
function transformer_select_move(weights, tokens, moves)

    isempty(moves) && return nothing

    logits = reversi_transformer(tokens, weights)

    scores = vec(logits[end, :])

    legal_tokens = [
        position_to_token(move)
        for move in moves
    ]

    best_index = argmax(scores[legal_tokens])

    return moves[best_index]
end


# ================================================================
# 12. TRANSFORMER PLAYER - Code after training the transformer
# ================================================================

import Serialization
struct TransformerPlayer{W} <: Reversi.Player
    weights::W
end

function load_transformer_player(path)
    checkpoint = Serialization.deserialize(path)
    return TransformerPlayer(checkpoint.weights)
end

function Reversi.get_move(
    player::TransformerPlayer,
    game::Reversi.ReversiGame
)
    moves = Reversi.valid_moves(game)
    isempty(moves) && return nothing

    board = Reversi.board_to_matrix(game)

    # The encoding must match the training dataset.
    current_player = game.current_player

    logits = board_transformer(
        board,
        current_player,
        player.weights
    )

    scores = vec(logits)

    legal_tokens = [
        position_to_token(move)
        for move in moves
    ]

    best_index = argmax(scores[legal_tokens])

    return moves[best_index]
end

