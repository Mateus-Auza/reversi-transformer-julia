# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

# Values a Node can Take
const Value = Union{
    Float64,          # Number
    Vector{Float64},  # vector
    Matrix{Float64},  # Matrix
    Array{Float64,3}, # 3-dim-tensor
    LinearAlgebra.Adjoint{Float64,Matrix{Float64}}, # Matrix transpose
}

# Converts a value of the Node into a Float64.
# Example: 3->3.0, [1,2,3]-> [1.0,2.0,3.0] ...
CGE.convert_value(::Type{Value}, value::Number) = Float64(value)
CGE.convert_value(::Type{Value}, value::AbstractVector) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractMatrix) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractArray{<:Number,3}) = Float64.(value)

# Constructs what is Reversedata-> Where derivatives are stored
mutable struct ReverseData{T}
    derivative::T
end

# Initialzes every Node as having a 0 derivative
# This enables the pullback to fill those derivatives
function CGE.metadata(::Type{ReverseData{T}}, value) where {T}
    return ReverseData{T}(zero(value))
end

# Constructs the Node
const VectNode{T} = CGE.Node{T,ReverseData{T}}

# For each non_output Node-> assign 0. If it is an output Node, assign 1
function CGE.seed_metadata!(data::ReverseData, is_output::Bool)
    data.derivative = is_output ? one(data.derivative) : zero(data.derivative)
end

# Added by Mateus
#--------------------------------

# Pullback implementation

# Ordinary Operations -> Scalar AD

# Operations - copied from the scalar AD Practical Session and added VectNode intead of Node
function CGE.pullback!(::typeof(+), f::VectNode, args::VectNode...)
    for arg in args
        arg.metadata.derivative += f.metadata.derivative
    end
end

function CGE.pullback!(::typeof(-), f::VectNode, x::VectNode, y::VectNode)
    x.metadata.derivative += f.metadata.derivative
    y.metadata.derivative -= f.metadata.derivative
end

function CGE.pullback!(::typeof(-), f::VectNode, x::VectNode)
    x.metadata.derivative -= f.metadata.derivative
end

function CGE.pullback!(::typeof(*), f::VectNode, x::VectNode, y::VectNode)
    x.metadata.derivative += f.metadata.derivative * y.value
    y.metadata.derivative += f.metadata.derivative * x.value
end

function CGE.pullback!(::typeof(^), f::VectNode, x::VectNode, y::VectNode)
    x.metadata.derivative+= f.metadata.derivative*y.value*x.value^(y.value-1)
end

function CGE.pullback!(::typeof(/), f::VectNode, x::VectNode, y::VectNode)
    x.metadata.derivative += f.metadata.derivative*(1/y.value)
    y.metadata.derivative -= f.metadata.derivative*(x.value/(y.value^2))
end

# Functions
function CGE.pullback!(::typeof(tanh), f::VectNode, x::VectNode)
    x.metadata.derivative += f.metadata.derivative* (1-tanh(x.value)^2)
end

function CGE.pullback!(::typeof(log), f::VectNode, x::VectNode)
    x.metadata.derivative += f.metadata.derivative*(1/x.value)
end

function CGE.pullback!(::typeof(exp), f::VectNode, x::VectNode)
    x.metadata.derivative += f.metadata.derivative*(exp(x.value))
end

# Broadcast operations -> Tensor AD





#--------------------------------------------
function gradient!(f, g::Flatten, x::Flatten, ::Type{T} = Value) where {T}
    x_nodes = Flatten(VectNode{T}.(x.components)) # Flatten Nodes - they could be any dimension
    
    expr = f(x_nodes)

    CGE.backward!(expr) # Evaluate the Nodes using the pullback!

    for i in eachindex(x.components)
        g.components[i] .= x_nodes.components[i].metadata.derivative # Copy the derivatives into each nodes onto g
    end
    return g
end

gradient(f, x, ::Type{T} = Value) where {T} = gradient!(f, zero(x), x, T)
