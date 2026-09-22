# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

const Value = Union{
    Float64,
    Vector{Float64},
    Matrix{Float64},
    Array{Float64,3},
    LinearAlgebra.Adjoint{Float64,Matrix{Float64}},
}
CGE.convert_value(::Type{Value}, value::Number) = Float64(value)
CGE.convert_value(::Type{Value}, value::AbstractVector) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractMatrix) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractArray{<:Number,3}) = Float64.(value)

mutable struct ReverseData{T}
    derivative::T
end
function CGE.metadata(::Type{ReverseData{T}}, value) where {T}
    return ReverseData{T}(zero(value))
end

const VectNode{T} = CGE.Node{T,ReverseData{T}}

function CGE.seed_metadata!(data::ReverseData, is_output::Bool)
    data.derivative = is_output ? one(data.derivative) : zero(data.derivative)
end

function gradient!(f, g::Flatten, x::Flatten, ::Type{T} = Value) where {T}
    x_nodes = Flatten(VectNode{T}.(x.components))
    expr = f(x_nodes)
    CGE.backward!(expr)
    for i in eachindex(x.components)
        g.components[i] .= x_nodes.components[i].metadata.derivative
    end
    return g
end

gradient(f, x, ::Type{T} = Value) where {T} = gradient!(f, zero(x), x, T)
