# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra

if !@isdefined(run_gradient_tests)
    include("models.jl")
    include("forward.jl")
    include("test_utils.jl")
end

@testset "First-order vectorized reverse AD" begin
    run_gradient_tests(Forward.gradient, HomeworkAD.gradient)
end
