# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT
# Reverse_vectorized.jl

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

# Important: T stands for TYPE PARAMETER. We need to put it at the end because of Julia Syntax

function CGE.pullback!(::typeof(+), f::VectNode{T}, args::VectNode{T}...) where {T}
    for arg in args
        arg.metadata.derivative += f.metadata.derivative
    end
end

function CGE.pullback!(::typeof(-), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative
    y.metadata.derivative -= f.metadata.derivative
end

function CGE.pullback!(::typeof(-), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative -= f.metadata.derivative
end

function CGE.pullback!(::typeof(*),f::VectNode{T},x::VectNode{T},y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * adjoint(y.value)
    y.metadata.derivative += adjoint(x.value) * f.metadata.derivative # See this adjoint
end

function CGE.pullback!(::typeof(^), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative+= f.metadata.derivative*y.value*x.value^(y.value-1)
end

function CGE.pullback!(::typeof(/), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(1/y.value)
    y.metadata.derivative -= f.metadata.derivative*(x.value/(y.value^2))
end

# Functions
function CGE.pullback!(::typeof(tanh), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative* (1-tanh(x.value)^2)
end

function CGE.pullback!(::typeof(log), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(1/x.value)
end

function CGE.pullback!(::typeof(exp), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(exp(x.value))
end

# --------------------------------------------
# sum
# --------------------------------------------
function CGE.pullback!(::typeof(sum), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative .+= f.metadata.derivative
end

# ------------------------------------------------------------
# ReLU - Need to define here Relu - else not defined in Main
# ------------------------------------------------------------
relu(x) = max.(0, x)

# -------------------------------------------------------------
# Softmax - We first define Softmax - Else not defined in Main
# -------------------------------------------------------------
function softmax(x::AbstractVector)
    ex = exp.(x .- maximum(x))
    return ex ./ sum(ex)
end


# Broadcast operations -> Tensor AD
# --------------------------------------------
# Helper: undo broadcasting
# --------------------------------------------

# Helper function to correct the shape of the gradient when broadcasting is involved.
function _sum_to_shape(g, x) # remember that g is formula of the x*, so some function of z.metadata.derivative and y 


    # Case 1: x is a scalar
    if x isa Number
        return sum(g)
    end

    # Example: x=2, y=[1,2,3] , z=x.*y , z.metadata.derivative= [2,4,-1]
    # x.metadata.derivative += z.metadata.derivative .* y.value = [2,8,-3] 
    # Dims are not good, so we need to sum([2,8,-3])=7


    # Case 2: g and x have the same shape
    if size(g) == size(x)
        return g
    end
    # Example: x=2, y=[1,2,3] , z=x.*y , z.metadata.derivative= [2,4,-1]
    # y.metadata.derivative += z.metadata.derivative .* x.value = [4,8,-2] -> No need to do nothing


    # Case 3: g and x have different shapes
    # Step A: Count the dims
    nd_g = ndims(g)
    nd_x = ndims(x)

    #padded_size = ntuple(
    #    i -> i <= nd_g - nd_x ? 1 :
    #         size(x, i - (nd_g - nd_x)),
    #    nd_g
    #)


    # Step B: Construct the padded shape (an extended shape with the goal of comparing with another shape)
    function padded_dimension(i)
        if i <= nd_x
            return size(x, i)
        else
            return 1
        end
    end
    # Example: x=rand(2,3), g= rand(2,3,4)
    # i=1-> 1<=2? size(x,1)=2
    # i=2-> 2<=2? size(x,2)=3
    # i=3-> 3>2? size(x,3)=1
    padded_size = ntuple(padded_dimension, nd_g)

    # padded_size= (2,3,1)


    # Step C: Find the dimensions to sum
    dims = Tuple(findall(
    i -> padded_size[i] == 1 && size(g, i) != 1, # All dimensions where the padded size is 1 and the size of g is not 1
    1:nd_g
    ))

    # Ex: dims= (3,)

    # Step D: Sum and reshape

    # Case 1: If no dims to sum, just reshape g to the size of x 
    if isempty(dims)
        return reshape(g, size(x))
    end
    # Case 2: If there are dims to sum, sum g along those dims and reshape to the size of x
    return reshape(sum(g, dims=dims), size(x))
end



# Tensor AD operations
# --------------------------------------------
# + 
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(+), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, y.value)
end


# --------------------------------------------
# -
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(-), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative -=
        _sum_to_shape(f.metadata.derivative, y.value)
end


# --------------------------------------------
# *
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(*), f::VectNode{T}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* y.value,
            x.value
        )

    y.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* x.value,
            y.value
        )
end


# --------------------------------------------
# /
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(/), f::VectNode{T}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./ y.value,
            x.value
        )

    y.metadata.derivative -=
        _sum_to_shape(
            f.metadata.derivative .* x.value ./ (y.value .^ 2),
            y.value
        )
end


# --------------------------------------------
# ^
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(^),f::VectNode{T}) where {T}

    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* y.value .*
            x.value .^ (y.value .- 1),
            x.value
        )
end


# --------------------------------------------
# tanh
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(tanh), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .*
            (1 .- tanh.(x.value).^2),
            x.value
        )
end


# --------------------------------------------
# exp
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(exp), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* exp.(x.value),
            x.value
        )
end


# --------------------------------------------
# log
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(log), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./ x.value,
            x.value
        )
end


# --------------------------------------------
# sqrt
# --------------------------------------------

function CGE._broadcast_pullback!(::typeof(sqrt), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./
            (2 .* sqrt.(x.value)),
            x.value
        )
end

#---------------------------------------------
# Sum - For the softmax - (we have sums of vectors)
#---------------------------------------------
function CGE.pullback!(
    ::typeof(sum),
    f::VectNode{T},
    x::VectNode{T},
    dims::VectNode{T},
) where {T}
    expanded_grad = f.metadata.derivative

    x.metadata.derivative .+=
        ones(size(x.value)) .* expanded_grad

    return f
end


#---------------------------------------------
# Maximum - For the Softmax (We have maximums)
#---------------------------------------------

function CGE.pullback!(
    ::typeof(maximum),
    f::VectNode{T},
    x::VectNode{T},
    dims::VectNode{T},
) where {T}
    mask = x.value .== f.value
    count_max = sum(mask)

    if count_max > 0
        x.metadata.derivative .+=
            mask .* (f.metadata.derivative ./ count_max)
    end

    return f
end


# --------------------------------------------
# ReLU
# --------------------------------------------

function CGE.pullback!(
    ::Val{:broadcast_relu},
    z::VectNode{T},
    x::VectNode{T},
) where {T}
    local_grad = ifelse.(x.value .> 0, z.metadata.derivative, 0.0)
    x.metadata.derivative .+= _sum_to_shape(local_grad, x.value)
    return z
end

# -----------------------------------------------
# Softmax
# ------------------------------------------------
function CGE.pullback!(
    ::Val{:softmax},
    z::VectNode{T},
    x::VectNode{T},
) where {T}
    p = z.value
    g = z.metadata.derivative

    x.metadata.derivative .+= p .* (g .- sum(g .* p))
    return z
end

# Exercice 2

# ============================================================
# Adjoint (matrix transpose) — reverse-mode pullback
# ============================================================

function CGE.pullback!(
    ::typeof(LinearAlgebra.adjoint),
    z::VectNode{T},
    x::VectNode{T},
) where {T}

    x.metadata.derivative .+=
        adjoint(z.metadata.derivative)

    return z
end



# ============================================================
# Row-wise softmax: numerical computation
# ============================================================

function softmax_rows(x)
    z = x .- maximum(x; dims=2)
    e = exp.(z)
    return e ./ sum(e; dims=2)
end


function CGE.pullback!(
    ::typeof(maximum),
    z::VectNode{T},
    x::VectNode{T}
) where {T}

    mask = x.value .== z.value
    count_max = sum(mask)

    x.metadata.derivative .+=
        mask .* (z.metadata.derivative ./ count_max)

    return z
end



# ============================================================
# Row-wise softmax: graph operation
# ============================================================

function softmax_rows(x::VectNode{T}) where {T}
    value = softmax_rows(x.value)

    return CGE.Node{T,ReverseData{T}}(
        :softmax_rows,
        [x],
        value,
        CGE.metadata(ReverseData{T}, value)
    )
end



# ============================================================
# Row-wise softmax: reverse-mode pullback
# ============================================================

function CGE.pullback!(
    ::Val{:softmax_rows},
    z::VectNode{T},
    x::VectNode{T},
) where {T}

    P = z.value
    U = z.metadata.derivative

    correction = sum(U .* P; dims=2)

    x.metadata.derivative .+=
        P .* (U .- correction)

    return z
end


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
