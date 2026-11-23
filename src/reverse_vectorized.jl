# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT
# PURPOSE
# Implement reverse-mode automatic differentiation for scalar and
# array-valued operations used in the Reversi Transformer.
#
# Expected context: included inside HomeworkAD, with CGE and
# LinearAlgebra available and Flatten defined elsewhere.

# ============================================================
# 1. SUPPORTED VALUES
# ============================================================
# A computation-graph node can hold a scalar, vector, matrix,
# 3-dimensional tensor, or the adjoint of a Float64 matrix.
# These are the numerical objects differentiated by this AD system.
const Value = Union{
    Float64,
    Vector{Float64},
    Matrix{Float64},
    Array{Float64,3},
    LinearAlgebra.Adjoint{Float64,Matrix{Float64}},
}

# Convert user-provided numeric values into Float64-based values.
# Broadcasting with a dot (.) converts every element of an array.
CGE.convert_value(::Type{Value}, value::Number) = Float64(value)
CGE.convert_value(::Type{Value}, value::AbstractVector) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractMatrix) = Float64.(value)
CGE.convert_value(::Type{Value}, value::AbstractArray{<:Number,3}) = Float64.(value)

# ============================================================
# 2. NODE METADATA: WHERE GRADIENTS ARE ACCUMULATED
# ============================================================
# Each node stores its derivative (also called an adjoint).
# T is the Julia type of that derivative, such as Float64 or Matrix{Float64}.
# `mutable` is needed because backpropagation updates the derivative.
mutable struct ReverseData{T}
    derivative::T
end

# New nodes start with zero accumulated derivative.
function CGE.metadata(::Type{ReverseData{T}}, value) where {T}
    return ReverseData{T}(zero(value))
end

# A VectNode is a computation-graph node with ReverseData metadata.
const VectNode{T} = CGE.Node{T,ReverseData{T}}

# At the beginning of backpropagation, seed the scalar output
# with derivative 1 (dL/dL = 1); initialize other nodes to 0.
function CGE.seed_metadata!(data::ReverseData, is_output::Bool)
    data.derivative = is_output ? one(data.derivative) : zero(data.derivative)
end


# ============================================================
# 3. BASIC SCALAR PULLBACKS
# ============================================================
# A pullback propagates an output derivative to the inputs.
# `f.metadata.derivative` is the upstream gradient dL/df.
# `x.metadata.derivative` accumulates dL/dx.
#
# Addition: f = x + y => dL/dx += dL/df, dL/dy += dL/df.
function CGE.pullback!(::typeof(+), f::VectNode{T}, args::VectNode{T}...) where {T}
    for arg in args
        arg.metadata.derivative += f.metadata.derivative
    end
end

# Subtraction: f = x - y. The derivative for y has a minus sign.
function CGE.pullback!(::typeof(-), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative
    y.metadata.derivative -= f.metadata.derivative
end

# Unary negation: f = -x.
function CGE.pullback!(::typeof(-), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative -= f.metadata.derivative
end

# Multiplication: f = x*y. Matrix-compatible adjoints implement
# the matrix multiplication chain rule; scalar cases are analogous.
function CGE.pullback!(::typeof(*),f::VectNode{T},x::VectNode{T},y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * adjoint(y.value)
    y.metadata.derivative += adjoint(x.value) * f.metadata.derivative
end

# Power: f = x^y. This implementation propagates to x only.
function CGE.pullback!(::typeof(^), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative+= f.metadata.derivative*y.value*x.value^(y.value-1)
end

# Division: f = x/y. Propagate derivatives to x and y.
function CGE.pullback!(::typeof(/), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(1/y.value)
    y.metadata.derivative -= f.metadata.derivative*(x.value/(y.value^2))
end

# Activation and elementary-function derivatives.
# tanh'(x) = 1 - tanh(x)^2.
function CGE.pullback!(::typeof(tanh), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative* (1-tanh(x.value)^2)
end

function CGE.pullback!(::typeof(log), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(1/x.value)
end

function CGE.pullback!(::typeof(exp), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative*(exp(x.value))
end

# Sum: every input element contributes with derivative 1.
function CGE.pullback!(::typeof(sum), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative .+= f.metadata.derivative
end

# ============================================================
# 4. NUMERICAL ACTIVATIONS
# ============================================================
# ReLU keeps positive values and replaces negative values with zero.
relu(x) = max.(0, x)

# Softmax maps a vector of logits into probabilities.
# Subtracting maximum(x) improves numerical stability.
function softmax(x::AbstractVector)
    ex = exp.(x .- maximum(x))
    return ex ./ sum(ex)
end


# ============================================================
# 5. BROADCAST GRADIENT SHAPES
# ============================================================
# Broadcasting can repeat a scalar or a size-1 array dimension.
# During the backward pass, repeated contributions must be SUMMED
# so the resulting gradient matches the original input shape.
#
# Example: x is scalar, y is vector, z = x .* y.
# Each z[j] depends on the same x, so dL/dx is the sum over j.
#
# Inputs:
#   g : upstream gradient contributions before shape reduction
#   x : original input value, whose shape we must recover
function _sum_to_shape(g, x)


    if x isa Number
        return sum(g)
    end


    if size(g) == size(x)
        return g
    end


    nd_g = ndims(g)
    nd_x = ndims(x)


    function padded_dimension(i)
        if i <= nd_x
            return size(x, i)
        else
            return 1
        end
    end
    padded_size = ntuple(padded_dimension, nd_g)


    dims = Tuple(findall(
    i -> padded_size[i] == 1 && size(g, i) != 1,
    1:nd_g
    ))


    if isempty(dims)
        return reshape(g, size(x))
    end
    return reshape(sum(g, dims=dims), size(x))
end


# ============================================================
# 6. ELEMENTWISE / BROADCAST PULLBACKS
# ============================================================
# These are distinct from matrix multiplication: .* means elementwise
# multiplication, and _sum_to_shape handles broadcast dimensions.
# For z = x .+ y, each input receives the upstream gradient.
function CGE._broadcast_pullback!(::typeof(+), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, y.value)
end


# Elementwise subtraction: x receives +gradient; y receives -gradient.
function CGE._broadcast_pullback!(::typeof(-), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative -=
        _sum_to_shape(f.metadata.derivative, y.value)
end


# Elementwise product: dz/dx = y and dz/dy = x.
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


# Elementwise division: dz/dx = 1/y; dz/dy = -x/y^2.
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


# Elementwise powers: propagate derivative to the base x.
function CGE._broadcast_pullback!(::typeof(^),f::VectNode{T}) where {T}

    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* y.value .*
            x.value .^ (y.value .- 1),
            x.value
        )
end


# Elementwise tanh activation.
function CGE._broadcast_pullback!(::typeof(tanh), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .*
            (1 .- tanh.(x.value).^2),
            x.value
        )
end


# Elementwise exponential: derivative is exp(x).
function CGE._broadcast_pullback!(::typeof(exp), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* exp.(x.value),
            x.value
        )
end


# Elementwise logarithm: derivative is 1/x.
function CGE._broadcast_pullback!(::typeof(log), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./ x.value,
            x.value
        )
end


# Elementwise square root: derivative is 1/(2*sqrt(x)).
function CGE._broadcast_pullback!(::typeof(sqrt), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./
            (2 .* sqrt.(x.value)),
            x.value
        )
end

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


function CGE.pullback!(
    ::Val{:broadcast_relu},
    z::VectNode{T},
    x::VectNode{T},
) where {T}
    local_grad = ifelse.(x.value .> 0, z.metadata.derivative, 0.0)
    x.metadata.derivative .+= _sum_to_shape(local_grad, x.value)
    return z
end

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
# 9. ROW-WISE SOFTMAX (USED BY SELF-ATTENTION)
# ============================================================
# Apply softmax independently to each matrix row.
# For attention scores (64 x 64), each row becomes a probability
# distribution over the 64 board positions.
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


# Graph-aware softmax: compute the numerical result and create
# a new node recording the operation and its input dependency.
function softmax_rows(x::VectNode{T}) where {T}
    value = softmax_rows(x.value)

    return CGE.Node{T,ReverseData{T}}(
        :softmax_rows,
        [x],
        value,
        CGE.metadata(ReverseData{T}, value)
    )
end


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
# 10. PUBLIC GRADIENT INTERFACE
# ============================================================
# f : scalar-valued loss function
# x : Flatten collection of model parameters
# g : preallocated Flatten collection where gradients are written
#
# 1. Wrap every parameter component in a computation-graph node.
# 2. Evaluate the loss and build its computation graph.
# 3. Run reverse-mode AD through CGE.backward!.
# 4. Copy each parameter's derivative into the output g.
#
# This computes gradients; it does NOT perform an Adam update.
function gradient!(f, g::Flatten, x::Flatten, ::Type{T} = Value) where {T}
    x_nodes = Flatten(VectNode{T}.(x.components))
    
    expr = f(x_nodes)

    CGE.backward!(expr)

    for i in eachindex(x.components)
        g.components[i] .= x_nodes.components[i].metadata.derivative
    end
    return g
end

# Convenience wrapper: allocate a zero gradient container, then
# call gradient! to fill it.
gradient(f, x, ::Type{T} = Value) where {T} = gradient!(f, zero(x), x, T)
