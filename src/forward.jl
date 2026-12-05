
# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

module Forward

# ============================================================
# 1. Dual number structure
# ============================================================

# A dual number represents x + εẋ, where ε² = 0.
# value: original numerical value (primal).
# derivative: propagated directional derivative (tangent).
#
# Allowing nested Dual numbers enables higher-order
# differentiation, such as Hessians.

struct Dual
    value::Union{Float64,Dual}
    derivative::Union{Float64,Dual}
end

# Convert ordinary numerical inputs to Float64.
Dual(value::Number, derivative::Number) = Dual(Float64(value), Float64(derivative))


# ============================================================
# 2. Basic Julia interface
# ============================================================

# Treat a Dual number as a scalar during broadcasting.
Base.broadcastable(value::Dual) = Ref(value)

# Constants have zero derivative.
Base.zero(::Dual) = Dual(0, 0)
Base.zero(::Type{Dual}) = Dual(0, 0)
Base.one(::Dual) = Dual(1, 0)


# ============================================================
# 3. Arithmetic operations
# ============================================================

# Overload standard arithmetic operations to propagate
# both the numerical value and its derivative.

# Addition rule: (x + y)' = x' + y'.
Base.:+(x::Dual, y::Dual) = Dual(x.value + y.value, x.derivative + y.derivative)
Base.:+(x::Dual, y::Number) = Dual(x.value + y, x.derivative)
Base.:+(x::Number, y::Dual) = y + x

# Subtraction rule: (x - y)' = x' - y'.
Base.:-(x::Dual, y::Dual) = Dual(x.value - y.value, x.derivative - y.derivative)
Base.:-(x::Dual, y::Number) = Dual(x.value - y, x.derivative)
Base.:-(x::Number, y::Dual) = Dual(x - y.value, -y.derivative)
Base.:-(x::Dual) = Dual(-x.value, -x.derivative)

# Multiplication and division by a constant.
# Ordinary numbers are treated as having zero derivative.
Base.:*(x::Dual, y::Number) = Dual(x.value * y, x.derivative * y)
Base.:*(x::Number, y::Dual) = y * x
Base.:/(x::Dual, y::Number) = Dual(x.value / y, x.derivative / y)

# Product rule: (xy)' = xy' + x'y.
Base.:*(x::Dual, y::Dual) =
    Dual(x.value * y.value, x.value * y.derivative + x.derivative * y.value)

# Quotient rule: (x/y)' = (x'y - xy') / y².
Base.:/(x::Dual, y::Dual) =
    Dual(x.value / y.value, (x.derivative * y.value - x.value * y.derivative) / y.value^2)

# Integer powers use exponentiation by squaring,
# relying on the overloaded arithmetic operations.
Base.:^(x::Dual, exponent::Integer) = Base.power_by_squaring(x, exponent)


# ============================================================
# 4. Nonlinear functions and comparisons
# ============================================================

# Apply the chain rule: (g(x))' = g'(x)x'.

# tanh derivative: (1 - tanh(x)²)x'.
Base.tanh(x::Dual) = Dual(tanh(x.value), (1 - tanh(x.value)^2) * x.derivative)

# Exponential derivative: exp(x)x'.
Base.exp(x::Dual) = Dual(exp(x.value), exp(x.value) * x.derivative)

# Logarithm derivative: x'/x.
Base.log(x::Dual) = Dual(log(x.value), x.derivative / x.value)

# Comparisons depend only on primal values,
# not on the propagated derivatives.
Base.isless(x::Dual, y::Number) = x.value < y
Base.isless(x::Number, y::Dual) = x < y.value
Base.isless(x::Dual, y::Dual) = x.value < y.value


# ============================================================
# 5. Gradient computation
# ============================================================

# Construct the canonical direction e_i:
# all entries are zero except the selected index.
#
# Example: onehot([x1, x2, x3], 2) = [0, 1, 0].
function onehot(values, index)
    result = zero(values)
    result[index] = one(result[index])
    return result
end

# Compute one partial derivative of a scalar-valued function.
# Seed the selected input with derivative 1 and all others with 0.
# A forward evaluation propagates this derivative to the output.
function gradient(f, x, index::Integer)
    dual = map(Dual, x, onehot(x, index))
    return f(dual).derivative
end

# Compute all partial derivatives and store them in result.
# Requires one forward evaluation per scalar input.
function gradient!(f, result, x)
    for index in eachindex(x)
        result[index] = gradient(f, x, index)
    end
    return result
end

# Allocate a gradient container with the same structure as x.
gradient(f, x) = gradient!(f, zero(x), x)


# ============================================================
# 6. Pushforward and Jacobian
# ============================================================

# Compute the Jacobian-vector product J_f(x)v.
# Seed each input derivative with its corresponding
# entry in direction, then perform one forward evaluation.
function pushforward(f, x, direction)
    dual = map(Dual, x, direction)
    return map(value -> value.derivative, f(dual))
end

# Compute one column of the Jacobian by choosing direction e_i.
jacobian(f, x, index::Integer) = pushforward(f, x, onehot(x, index))

# Compute the complete Jacobian by concatenating its columns.
# Requires one forward evaluation per scalar input.
jacobian(f, x) = reduce(hcat, map(index -> jacobian(f, x, index), eachindex(x)))


# ============================================================
# 7. Higher-order derivatives
# ============================================================

# The Hessian is the Jacobian of the gradient:
# H_f(x) = J_(∇f)(x).
hessian(f, x) = jacobian(value -> gradient(f, value), x)

# Hessian-vector product: H_f(x)v.
# Differentiate the gradient along the given direction
# without explicitly constructing the full Hessian.
hvp(f, x, direction) = pushforward(value -> gradient(f, value), x, direction)

end
