# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

module HomeworkAD

import ComputationGraphExplorer as CGE
import LinearAlgebra

include("flatten.jl")
include("reverse_vectorized.jl")
include("reversi.jl")

export Flatten,
    Value, VectNode, gradient, gradient!, PositionalPlayer, load_positional_player

end
