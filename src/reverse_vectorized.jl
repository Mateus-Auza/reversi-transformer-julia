# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

# Vectorized reverse-mode automatic differentiation.


# 1. Supported numerical types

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


# 2. Computation graph and gradient storage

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


# 3. Basic pullbacks

# Accumulate gradients from multiple paths in the computation graph.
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

# Matrix multiplication pullback.
function CGE.pullback!(::typeof(*), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * adjoint(y.value)
    y.metadata.derivative += adjoint(x.value) * f.metadata.derivative
end

# Power with a constant exponent.
function CGE.pullback!(::typeof(^), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * y.value * x.value^(y.value-1)
end

function CGE.pullback!(::typeof(/), f::VectNode{T}, x::VectNode{T}, y::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * (1/y.value)
    y.metadata.derivative -= f.metadata.derivative * (x.value/(y.value^2))
end

function CGE.pullback!(::typeof(tanh), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * (1-tanh(x.value)^2)
end

function CGE.pullback!(::typeof(log), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * (1/x.value)
end

function CGE.pullback!(::typeof(exp), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative += f.metadata.derivative * exp(x.value)
end

function CGE.pullback!(::typeof(sum), f::VectNode{T}, x::VectNode{T}) where {T}
    x.metadata.derivative .+= f.metadata.derivative
end


# 4. Activation functions

relu(x) = max.(0, x)

function softmax(x::AbstractVector)
    ex = exp.(x .- maximum(x))
    return ex ./ sum(ex)
end


# 5. Broadcast gradient shape reduction

# Sum broadcast gradient contributions to recover the input shape.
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


# 6. Elementwise pullbacks

function CGE._broadcast_pullback!(::typeof(+), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, y.value)
end

function CGE._broadcast_pullback!(::typeof(-), f::CGE.Node{T,ReverseData{T}}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(f.metadata.derivative, x.value)

    y.metadata.derivative -=
        _sum_to_shape(f.metadata.derivative, y.value)
end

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

# Elementwise power with a constant exponent.
function CGE._broadcast_pullback!(::typeof(^), f::VectNode{T}) where {T}
    x, y = f.args

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* y.value .*
            x.value .^ (y.value .- 1),
            x.value
        )
end

function CGE._broadcast_pullback!(::typeof(tanh), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .*
            (1 .- tanh.(x.value).^2),
            x.value
        )
end

function CGE._broadcast_pullback!(::typeof(exp), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative .* exp.(x.value),
            x.value
        )
end

function CGE._broadcast_pullback!(::typeof(log), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./ x.value,
            x.value
        )
end

function CGE._broadcast_pullback!(::typeof(sqrt), f::VectNode{T}) where {T}
    x = f.args[1]

    x.metadata.derivative +=
        _sum_to_shape(
            f.metadata.derivative ./
            (2 .* sqrt.(x.value)),
            x.value
        )
end


# 7. Reduction operations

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


# 8. Specialized pullbacks

function CGE.pullback!(
    ::Val{:broadcast_relu},
    z::VectNode{T},
    x::VectNode{T},
) where {T}

    local_grad = ifelse.(x.value .> 0, z.metadata.derivative, 0.0)

    x.metadata.derivative .+= _sum_to_shape(local_grad, x.value)

    return z
end

# Compute the softmax vector-Jacobian product directly.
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


# 9. Row-wise softmax for self-attention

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

# Record row-wise softmax as a single graph operation.
function softmax_rows(x::VectNode{T}) where {T}

    value = softmax_rows(x.value)

    return CGE.Node{T,ReverseData{T}}(
        :softmax_rows,
        [x],
        value,
        CGE.metadata(ReverseData{T}, value)
    )
end

# Row-wise vector-Jacobian product without explicit Jacobians.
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


# 10. Reverse-mode gradient

function gradient!(f, g::Flatten, x::Flatten, ::Type{T} = Value) where {T}

    x_nodes = Flatten(VectNode{T}.(x.components))

    # Forward pass.
    expr = f(x_nodes)

    # Backward pass.
    CGE.backward!(expr)

    for i in eachindex(x.components)
        g.components[i] .= x_nodes.components[i].metadata.derivative
    end

    return g
end

gradient(f, x, ::Type{T} = Value) where {T} = gradient!(f, zero(x), x, T)