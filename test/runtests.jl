# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra
import Random

Random.seed!(42)

include("test_elementary.jl")
include("test_reversi.jl")
include("models.jl")
include("forward.jl")
include("test_utils.jl")
include("test_first_order.jl")
include("test_more_layers.jl")
include("test_second_order.jl")
