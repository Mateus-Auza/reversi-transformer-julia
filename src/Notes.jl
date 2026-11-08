# =====================================
# Initialization notes
# =====================================

# 1. Use Julia REPL (run a Julia line)

# 2. Click: CrtlAlt + ]

# 3. run >> activate Homework-group-19\\

# Git usage (Powershell):

# 1. cd homeworkad-group-19 
# 2. ls -Force
# 3. git status
# 4. git add. > git commit -m > git push
#---------------------------------------------
# How to initialize CGE - if it does not work
#---------------------------------------------

# 1. using Pkg
# 2. Pkg.instantiate()
# 3. using ComputationGraphExplorer

# -----------------------------
# If Main conflicts in an existing global -> restart Julia REPL
# -----------------------------


# =================================================
# Important things from the CGE Explorer file
# =================================================
"""
# 1. A node has 4 pieces of information

mutable struct Node{T,M}
    op::Union{Nothing,Symbol}   # Operation
    args::Vector{Node{T,M}}     # Input Nodes
    value::T                    # Numerical result
    metadata::M                 # Our reverseData
end

# 2. Constants are just Nodes with op == Nothing

function Node{T,M}(value) where {T,M}
    converted = _value(T, value)
    return Node{T,M}(nothing, Node{T,M}[], converted, metadata(M, converted))
end

# 3. We need to do step 3 and 5 (CGE does all the work)

----
1. Build graph
       ↓
2. topological_order
       ↓
3. seed all derivatives
       ↓
4. traverse graph backwards
       ↓
5. call pullback! for each node
---

# 4. pullback!(node) dispatches according to the operation - CGE already knows which function to call

 Example:
 z = x * y
   ↓
 Node has: 
z.op == :*
z.args == [x, y]
   ↓
 CGE does:
 pullback!(*, z, x, y)
"""

#--------------------------------------
# Pullback implementation in CGE
#--------------------------------------

"""
function pullback!(node::Node)
    isnothing(node.op) && return node
    if node.op == :+
        if length(node.args) == 1
            pullback!(+, node, node.args[1])
        else
            pullback!(+, node, node.args[1], node.args[2])
        end
    elseif node.op == :-
        if length(node.args) == 1
            pullback!(-, node, node.args[1])
        else
            pullback!(-, node, node.args[1], node.args[2])
        end
    elseif node.op == :*
        if length(node.args) == 1
            pullback!(*, node, node.args[1])
        else
            pullback!(*, node, node.args[1], node.args[2])
        end
    elseif node.op == :/
        pullback!(/, node, node.args[1], node.args[2])
    elseif node.op == :^
        pullback!(^, node, node.args[1], node.args[2])
    elseif node.op == :tanh
        pullback!(tanh, node, node.args[1])
    elseif node.op == :exp
        pullback!(exp, node, node.args[1])
    elseif node.op == :log
        pullback!(log, node, node.args[1])
    elseif node.op == :sqrt
        pullback!(sqrt, node, node.args[1])
    elseif node.op == :sum
        pullback!(sum, node, node.args[1])
    elseif node.op == :sum_dims
        pullback!(sum, node, node.args[1], node.args[2])
    elseif node.op == :maximum
        pullback!(maximum, node, node.args[1])
    elseif node.op == :maximum_dims
        pullback!(maximum, node, node.args[1], node.args[2])
    elseif node.op == :adjoint
        pullback!(LinearAlgebra.adjoint, node, node.args[1])
    elseif node.op == :hcat
        pullback!(hcat, node, node.args...)
    elseif node.op == :getindex_rows
        pullback!(getindex, node, node.args[1], node.args[2])
    elseif node.op == _broadcast_symbol(+)
        _broadcast_pullback!(+, node)
    elseif node.op == _broadcast_symbol(-)
        _broadcast_pullback!(-, node)
    elseif node.op == _broadcast_symbol(*)
        _broadcast_pullback!(*, node)
    elseif node.op == _broadcast_symbol(/)
        _broadcast_pullback!(/, node)
    elseif node.op == _broadcast_symbol(^)
        _broadcast_pullback!(^, node)
    elseif node.op == _broadcast_symbol(tanh)
        _broadcast_pullback!(tanh, node)
    elseif node.op == _broadcast_symbol(exp)
        _broadcast_pullback!(exp, node)
    elseif node.op == _broadcast_symbol(log)
        _broadcast_pullback!(log, node)
    elseif node.op == _broadcast_symbol(sqrt)
        _broadcast_pullback!(sqrt, node)
    elseif node.op == _broadcast_symbol(min)
        _broadcast_pullback!(min, node)
    elseif node.op == _broadcast_symbol(max)
        _broadcast_pullback!(max, node)
    else
        pullback!(Val(node.op), node, node.args...)
    end
    return node
end
"""

#----------------------------------------------------------------------
# Inspection of CGE in Julia REPL - important for the relu and softmax
#----------------------------------------------------------------------
"""
import ComputationGraphExplorer as CGE

path = pathof(CGE)
lines = readlines(path)

for i in 170:min(270, length(lines))
    println(lpad(i, 4), ": ", lines[i])
end
"""
# Important line: pullback!(Val(node.op), node, node.args...) 

# For each custom function, we need to use the Val(node) -> It tells julia that we are building a custom function





