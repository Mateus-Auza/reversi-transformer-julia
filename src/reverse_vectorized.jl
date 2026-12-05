
# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

# Vectorized reverse-mode automatic differentiation.
# Requires CGE, LinearAlgebra and Flatten.


# ============================================================
# 1. SUPPORTED NUMERICAL TYPES
# ============================================================

# Unlike scalar AD, a single graph node can represent
# an entire vector, matrix or 3-dimensional tensor.
const Value = Union{
    Float64,
    Vector{Float64},
    Matrix{Float64},
    Array{Float64,3},
    LinearAlgebra.Adjoint{Float64,Matrix{Float64}},
}

# Convert numerical inputs into supported Float64-based types.
CGE.convert_value(::Type{Value}, value::Number) = Float64(value)
CGE.convert_value(::Type{Value}, value::AbstractVector) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractMatrix) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractArray{<:Number,3}) = Float64.(value)


# ============================================================
# 2. COMPUTATION GRAPH AND GRADIENT STORAGE
# ============================================================

# Stores the accumulated derivative dL/dx of a graph node.
# Mutable because derivatives are updated during backpropagation.
mutable struct ReverseData{T}
    derivative::T
end

# Initialize the derivative with zeros of the same shape as value.
function CGE.metadata(::Type{ReverseData{T}}, value) where {T}
    return ReverseData{T}(zero(value))
end

# Alias for a computation-graph node supporting reverse-mode AD.
const VectNode{T} = CGE.Node{T,ReverseData{T}}

# Initialize backpropagation:
# output node: dL/dL = 1
# all other nodes: accumulated derivative = 0
function CGE.seed_metadata!(data::ReverseData, is_output::Bool)
    data.derivative = is_output ? one(data.derivative) : zero(data.derivative)
end


# ============================================================
# 3. BASIC PULLBACKS
# ============================================================

# A pullback propagates derivatives from an output node
# to its input nodes using the chain rule.
#
# f.metadata.derivative = upstream gradient dL/df
# x.metadata.derivative = accumulated gradient dL/dx
#
# Use += because a node may contribute to the loss
# through multiple paths in the computation graph.


# Addition: f = x + y
# Both inputs receive the upstream gradient.
function CGE.pullback!(::typeof(+), f::VectNode{T}, args::VectNode{T}...) where {T}
    for arg in args
        arg.metadata.derivative += f.metadata.derivative
    end
end

# Subtraction: f = x - y
function CGE.pullback!(::typeof(-), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative
    y.metadata.derivative -= f.metadata.derivative
end

# Unary negation: f = -x
function CGE.pullback!(::typeof(-), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative -= f.metadata.derivative
end

# Matrix multiplication: F = XY
# dL/dX = (dL/dF)Yᵀ
# dL/dY = Xᵀ(dL/dF)
# Also applies to ordinary real scalar multiplication.
function CGE.pullback!(::typeof(*),f::VectNode{T},x::VectNode{T},y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * adjoint(y.value)
    y.metadata.derivative += adjoint(x.value) * f.metadata.derivative
end

# Power: f = x^y
# Only differentiates with respect to the base x.
function CGE.pullback!(::typeof(^), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative+= f.metadata.derivative*y.value*x.value^(y.value-1)
end

# Division: f = x/y
function CGE.pullback!(::typeof(/), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(1/y.value)
    y.metadata.derivative -= f.metadata.derivative*(x.value/(y.value^2))
end

# Elementary functions: multiply the upstream gradient
# by the corresponding local derivative.

function CGE.pullback!(::typeof(tanh), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative* (1-tanh(x.value)^2)
end

function CGE.pullback!(::typeof(log), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(1/x.value)
end

function CGE.pullback!(::typeof(exp), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(exp(x.value))
end

# Sum: every input element receives the upstream gradient.
function CGE.pullback!(::typeof(sum), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative .+= f.metadata.derivative
end


# ============================================================
# 4. NUMERICAL ACTIVATION FUNCTIONS - not important
# ============================================================
relu(x) = max.(0, x)

# Convert logits into probabilities.
# Subtract the maximum for numerical stability.
function softmax(x::AbstractVector)
    ex = exp.(x .- maximum(x))
    return ex ./ sum(ex)
end


# ============================================================
# 5. BROADCAST GRADIENT SHAPE REDUCTION
# ============================================================

# Broadcasting can reuse the same input multiple times.
# During backpropagation, sum these contributions to recover
# a gradient with the same shape as the original input x.
#
# Example: adding a bias vector to every matrix column.
# The bias gradient must sum contributions across columns.

function _sum_to_shape(g, x)

    # A broadcast scalar receives all gradient contributions.
    if x isa Number
        return sum(g)
    end

    # No reduction is needed if the shapes already match.
    if size(g) == size(x)
        return g
    end

    nd_g = ndims(g)
    nd_x = ndims(x)

    # Treat missing dimensions of x as dimensions of size 1.
    function padded_dimension(i)
        if i <= nd_x
            return size(x, i)
        else
            return 1
        end
    end

    padded_size = ntuple(padded_dimension, nd_g)

    # Identify dimensions expanded during broadcasting.
    dims = Tuple(findall(
        i -> padded_size[i] == 1 && size(g, i) != 1,
        1:nd_g
    ))

    if isempty(dims)
        return reshape(g, size(x))
    end

    # Sum repeated contributions and restore the input shape.
    return reshape(sum(g, dims=dims), size(x))
end


# ============================================================
# 6. ELEMENTWISE / BROADCAST PULLBACKS
# ============================================================

# Unlike matrix operations, broadcast operations apply
# differentiation rules element by element.
#
# _sum_to_shape ensures each gradient matches its input shape.


# Elementwise addition: z = x .+ y
function CGE._broadcast_pullback!(::typeof(+), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, y.value)
end


# Elementwise subtraction: z = x .- y
function CGE._broadcast_pullback!(::typeof(-), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative -=
        _sum_to_shape(f.metadata.derivative, y.value)
end


# Elementwise multiplication: z = x .* y
# Apply the product rule element by element.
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


# Elementwise division: z = x ./ y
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


# Elementwise power: differentiate with respect to x only.
function CGE._broadcast_pullback!(::typeof(^),f::VectNode{T}) where {T}

    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* y.value .*
            x.value .^ (y.value .- 1),
            x.value
        )
end


# Elementwise tanh: used in the Transformer FFN.
# Local derivative: 1 - tanh(x)^2.
function CGE._broadcast_pullback!(::typeof(tanh), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .*
            (1 .- tanh.(x.value).^2),
            x.value
        )
end


# Elementwise exponential.
function CGE._broadcast_pullback!(::typeof(exp), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* exp.(x.value),
            x.value
        )
end


# Elementwise logarithm.
function CGE._broadcast_pullback!(::typeof(log), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./ x.value,
            x.value
        )
end


# Elementwise square root.
function CGE._broadcast_pullback!(::typeof(sqrt), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./
            (2 .* sqrt.(x.value)),
            x.value
        )
end


# ================================================================
# 7. REDUCTION OPERATIONS - Not important because I don't use them in the Transformer
# ================================================================

# Sum along dimensions: broadcast the upstream gradient
# back to the original input shape.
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


# Maximum: propagate gradients to the maximum elements.
# This implementation divides by the total number of maxima.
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


# ============================================================
# 8. SPECIALIZED PULLBACKS
# ============================================================

# ReLU: propagate gradients only where x > 0.
# Not needed, we used tanh in the Transformer FFN instead of ReLU.
function CGE.pullback!(
    ::Val{:broadcast_relu},
    z::VectNode{T},
    x::VectNode{T},
) where {T}

    local_grad = ifelse.(x.value .> 0, z.metadata.derivative, 0.0)

    x.metadata.derivative .+= _sum_to_shape(local_grad, x.value)

    return z
end


# Softmax backward pass.
# p = softmax probabilities
# g = upstream gradient
#
# Compute the vector-Jacobian product directly:
# dL/dx = p .* (g - sum(g .* p))
# No explicit softmax Jacobian is constructed.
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


# Adjoint operation: transpose the upstream gradient
# to recover the original input orientation.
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
# 9. ROW-WISE SOFTMAX — SELF-ATTENTION
# ============================================================

# Apply softmax independently to each matrix row.
# Each row of the attention matrix becomes a probability
# distribution over the available board positions.
function softmax_rows(x)

    z = x .- maximum(x; dims=2)
    e = exp.(z)

    return e ./ sum(e; dims=2)
end


# Global maximum: distribute the upstream gradient
# equally among elements attaining the maximum.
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


# Graph-aware forward operation:
# 1. Compute the numerical softmax.
# 2. Create a graph node recording the operation and its input.
# 3. Initialize its derivative metadata.
function softmax_rows(x::VectNode{T}) where {T}

    value = softmax_rows(x.value)

    return CGE.Node{T,ReverseData{T}}(
        :softmax_rows,
        [x],
        value,
        CGE.metadata(ReverseData{T}, value)
    )
end


# Row-wise softmax backward pass.
# P = attention probabilities
# U = upstream gradient
#
# Compute the vector-Jacobian product independently
# for each row, without constructing Jacobian matrices.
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


# ============================================================
# 10. COMPLETE REVERSE-MODE GRADIENT
# ============================================================

# f: scalar-valued loss function.
# x: Flatten containing model parameter arrays.
# g: preallocated Flatten containing parameter gradients.

function gradient!(f, g::Flatten, x::Flatten, ::Type{T} = Value) where {T}

    # Wrap each parameter array in a computation-graph node.
    x_nodes = Flatten(VectNode{T}.(x.components))

    # Forward pass: evaluate the loss and build the graph.
    expr = f(x_nodes)

    # Backward pass: propagate and accumulate all derivatives.
    CGE.backward!(expr)

    # Extract the gradients from the parameter nodes.
    for i in eachindex(x.components)
        g.components[i] .= x_nodes.components[i].metadata.derivative
    end

    return g
end

# Allocate a gradient container and compute the full gradient.
gradient(f, x, ::Type{T} = Value) where {T} = gradient!(f, zero(x), x, T)


"""
function backward!(output::Node, order)
    for node in order
        seed_metadata!(node.metadata, node === output)
    end
    for index in Iterators.reverse(eachindex(order))
        pullback!(order[index])
    end
    return output
end
"""