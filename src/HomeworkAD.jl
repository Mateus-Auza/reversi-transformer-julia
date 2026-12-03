# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT
# HomeworkAD.jl
module HomeworkAD

import ComputationGraphExplorer as CGE
import LinearAlgebra
import Reversi

# Solution from LabAD, useful to compare with our reverse solution in the tests
include("forward.jl")
include("flatten.jl")
include("reverse_vectorized.jl")
include("board_transformer.jl")

include("positional_player.jl")

# Our AI to be used in the championship
include("reversi.jl")
include("wthor.jl")

export Forward,
    Flatten,
    Value,
    VectNode,
    gradient,
    gradient!,
    Player,
    PositionalPlayer,
    load_positional_player,
    TransformerPlayer,
    load_transformer_player,
    board_transformer,
    board_state_loss,
    position_to_token,
    download_wthor,
    read_wthor_records
end