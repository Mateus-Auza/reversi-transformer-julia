# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import Reversi
import SafeTensors

# This player is a placeholder to show you
# 1) the API to implement to be usable in the tournament
# 2) how to deserialize weights with SafeTensors.jl
# Replace it by your own player using a transformer during Part 2 of the project!

"""
    PositionalPlayer(square_weights)

A small Reversi model that assigns a learned score to each square and selects
the legal move with the largest score.
"""
struct PositionalPlayer{M<:AbstractMatrix} <: Reversi.Player
    square_weights::M

    function PositionalPlayer(square_weights::M) where {M<:AbstractMatrix}
        size(square_weights) == (8, 8) ||
            throw(DimensionMismatch("square weights must have size (8, 8)"))
        return new{M}(square_weights)
    end
end

function Reversi.get_move(player::PositionalPlayer, game::Reversi.ReversiGame)
    moves = Reversi.valid_moves(game)
    isempty(moves) && return nothing
    return argmax(move -> player.square_weights[move.row, move.col], moves)
end

"""Load a `PositionalPlayer` from a SafeTensors checkpoint."""
function load_positional_player(path)
    tensors = SafeTensors.deserialize(path)
    haskey(tensors, "square_weights") ||
        throw(ArgumentError("checkpoint does not contain `square_weights`"))
    return PositionalPlayer(tensors["square_weights"])
end
