#Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
#SPDX-License-Identifier: MIT
using HomeworkAD
using Test
import HomeworkAD: Player
import LinearAlgebra

#PART 0: Tournament compatibility
@time include("test_reversi.jl")

#PART 1: Automatic differentiation

@time include("test_elementary.jl")
include("models.jl")
include("test_utils.jl")
@time include("test_first_order.jl")
@time include("test_more_layers.jl")

# PART 2: Transformer and Reversi

@time include("test_wthor.jl")
@time include("test_attention.jl")
@time include("test_checkpoint.jl")
@time include("test_move_selection.jl")
@time include("test_board_gradients.jl")
@time include("test_transformer_player.jl")

# Part 3

# To test your second-order AD on neural networks, uncomment this tests
#include("test_second_order.jl")
