
# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

# ============================================================
# 1. Flatten structure and constructors
# ============================================================

"""
    Flatten(components...)

Lazily represent multiple arrays as a single vector, equivalent to
`reduce(vcat, vec.(components))`, without copying their elements.

The original arrays retain their shapes and storage.

Example:
    W = [1 3; 2 4]
    b = [5, 6]
    f = Flatten(W, b)

    collect(f)  # [1, 2, 3, 4, 5, 6]
    f[5] = 100  # Also modifies b[1]
"""
struct Flatten{A}
    components::Vector{A}

    function Flatten{A}(components::Vector) where {A}
        return new{A}(components)
    end
end

# 2. Automatically determine the component type.
function Flatten(components::Vector)
    A = Union{unique(typeof.(components))...}
    return Flatten{A}(components)
end


# 3. Handle a single numerical vector.
function Flatten(components::Vector{<:Number})
    return Flatten([components])
end


# 4. Accept multiple arrays as separate arguments.
Flatten(args...) = Flatten(collect(args))


# ============================================================
# 2. Vector-like interface - NOt important
# ============================================================

# Total number of scalar elements across all components.
Base.length(v::Flatten) = sum(length, v.components)

# Represent Flatten as a one-dimensional collection.
Base.size(v::Flatten) = (length(v),)
Base.eachindex(v::Flatten) = Base.axes1(v)

# Do not require the component types to define eltype.
Base.IteratorEltype(::Type{<:Flatten}) = Base.EltypeUnknown()

# Horizontal concatenation requires materializing ordinary vectors,
# since Flatten does not support a two-dimensional representation.
function Base.reduce(::typeof(hcat), v::Vector{<:Flatten})
    reduce(hcat, collect.(v))
end

# Enable iteration, including for loops and collect(f).
function Base.iterate(A::Flatten, state = (eachindex(A),))
    y = iterate(state...)
    y === nothing && return nothing
    A[y[1]], (state[1], Base.tail(y)...)
end


# ============================================================
# 3. Global-to-local indexing
# ============================================================

# Convert a global flattened index i into:
#   j: component index
#   k: local linear index within that component
#
# Example: component lengths = [4, 2, 2]
#          i = 6 -> (j = 2, k = 2)
#
# Worst-case complexity: O(number of components).
function unflatten_index(f::Flatten, i)

    k = i

    for j in eachindex(f.components)

        # Check whether the index belongs to the current component.
        if 1 <= k <= length(f.components[j])
            return (j, k)
        end

        # Skip the current component and adjust the local index.
        k -= length(f.components[j])
    end

    # The requested index is outside the flattened vector.
    throw(BoundsError(f, i))
end


# ============================================================
# 4. Reading and modifying elements
# ============================================================

# Read an element using its global flattened index: f[i].
function Base.getindex(f::Flatten, i)
    j, k = unflatten_index(f, i)
    return f.components[j][k]
end

# Modify an element using its global index: f[i] = v.
# The modification directly affects the original component array.
function Base.setindex!(f::Flatten, v, i)
    j, k = unflatten_index(f, i)
    return f.components[j][k] = v
end


# ============================================================
# 5. Creating new Flatten objects
# ============================================================

# Allocate new arrays with the same component shapes
# but with element type T. Values are not initialized.
function Base.similar(f::Flatten, ::Type{T}) where {T}
    return Flatten(similar.(f.components, T))
end

# Create zero-filled arrays with the same component shapes.
# Useful for initializing gradients or adjoints in reverse-mode AD.
function Base.zero(f::Flatten)
    return Flatten(zero.(f.components))
end


# ============================================================
# 6. Element-wise operations
# ============================================================

# In-place map: apply f to each source element and store
# the result in the existing destination.
# Required because Flatten is not a subtype of AbstractArray.
function Base.map!(f, dest::Flatten, A)

    for (i, j) in zip(eachindex(dest), eachindex(A))
        dest[i] = f(A[j])
    end

    return dest
end

# Binary map: apply an operation to corresponding elements
# of two Flatten objects with compatible component structures.
#
# Example: map(+, parameters, gradients)
#
# Operates directly on component arrays, avoiding repeated
# global-to-local scalar indexing.
function Base.map(op, a::Flatten, b::Flatten)
    return Flatten(map(a.components, b.components) do x, y
        map(op, x, y)
    end)
end

# Unary map: apply an operation to every element while
# preserving the original component shapes.
#
# Example: map(x -> 2*x, parameters)
function Base.map(op, a::Flatten)
    return Flatten(map(a.components) do x
        map(op, x)
    end)
end
