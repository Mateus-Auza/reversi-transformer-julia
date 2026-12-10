# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT


# 1. Flatten structure and constructors

"""
    Flatten(components...)

Represent multiple arrays as a single vector without copying
their elements, preserving their original shapes and storage.
"""
struct Flatten{A}
    components::Vector{A}

    function Flatten{A}(components::Vector) where {A}
        return new{A}(components)
    end
end

function Flatten(components::Vector)
    A = Union{unique(typeof.(components))...}
    return Flatten{A}(components)
end

function Flatten(components::Vector{<:Number})
    return Flatten([components])
end

Flatten(args...) = Flatten(collect(args))


# 2. Collection interface

Base.length(v::Flatten) = sum(length, v.components)
Base.size(v::Flatten) = (length(v),)
Base.eachindex(v::Flatten) = Base.axes1(v)

Base.IteratorEltype(::Type{<:Flatten}) = Base.EltypeUnknown()

function Base.reduce(::typeof(hcat), v::Vector{<:Flatten})
    reduce(hcat, collect.(v))
end

function Base.iterate(A::Flatten, state = (eachindex(A),))
    y = iterate(state...)
    y === nothing && return nothing
    A[y[1]], (state[1], Base.tail(y)...)
end


# 3. Global-to-local indexing

# Map a flattened index to its component and local index.
function unflatten_index(f::Flatten, i)

    k = i

    for j in eachindex(f.components)

        if 1 <= k <= length(f.components[j])
            return (j, k)
        end

        k -= length(f.components[j])
    end

    throw(BoundsError(f, i))
end


# 4. Element access and modification

function Base.getindex(f::Flatten, i)
    j, k = unflatten_index(f, i)
    return f.components[j][k]
end

# Modify the original component array directly.
function Base.setindex!(f::Flatten, v, i)
    j, k = unflatten_index(f, i)
    return f.components[j][k] = v
end


# 5. Creating new Flatten objects

function Base.similar(f::Flatten, ::Type{T}) where {T}
    return Flatten(similar.(f.components, T))
end

function Base.zero(f::Flatten)
    return Flatten(zero.(f.components))
end


# 6. Elementwise operations

function Base.map!(f, dest::Flatten, A)

    for (i, j) in zip(eachindex(dest), eachindex(A))
        dest[i] = f(A[j])
    end

    return dest
end

# Operate directly on components to avoid repeated scalar indexing.
function Base.map(op, a::Flatten, b::Flatten)
    return Flatten(map(a.components, b.components) do x, y
        map(op, x, y)
    end)
end

function Base.map(op, a::Flatten)
    return Flatten(map(a.components) do x
        map(op, x)
    end)
end