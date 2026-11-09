
using HomeworkAD
using Serialization
using BenchmarkTools
using Printf
using Random
using Statistics

# ============================================================
# 1. Configuration
# ============================================================

const EMBEDDING_DIMS = [32, 16, 8]
const RNG_SEED = 42

# Keep the feedforward width proportional to embedding size
# d_ff = 2d, matching your trained d=16, d_ff=32 model.

# ============================================================
# 2. Load checkpoint and validation data
# ============================================================

checkpoint = deserialize(
    "checkpoints/board_transformer_full_best.jls"
)

trained_weights = checkpoint.weights

validation_data = deserialize(
    "data/processed/val_board.jls"
)

example = validation_data[1]

# ============================================================
# 3. Initialize Transformer weights for each dimension
# ============================================================

function initialize_weights(rng, d)
    d_ff = 2 * d

    components = [
        randn(rng, 4, d) .* sqrt(2 / (4 + d)),
        randn(rng, d, d) .* sqrt(1 / d),
        randn(rng, d, d) .* sqrt(1 / d),
        randn(rng, d, d) .* sqrt(1 / d),
        randn(rng, d, d_ff) .* sqrt(2 / (d + d_ff)),
        randn(rng, d_ff, d) .* sqrt(2 / (d_ff + d)),
        randn(rng, d, 1) .* sqrt(2 / (d + 1))
    ]

    return HomeworkAD.Flatten(components)
end

# ============================================================
# 4. Benchmark one architecture
# ============================================================

function benchmark_dimension(d, example, trained_weights)

    rng = MersenneTwister(RNG_SEED + d)

    weights = if d == 16
        trained_weights
    else
        initialize_weights(rng, d)
    end

    loss_function(w) = HomeworkAD.board_state_loss(w, example)

    grad_storage = zero(weights)

    println("\n============================================")
    println("Benchmarking embedding dimension d = $d")
    println("Feedforward dimension d_ff = $(2*d)")
    println("============================================")

    # Warm-up: compile and verify forward/backward execution
    loss_function(weights)

    HomeworkAD.gradient!(
        loss_function,
        grad_storage,
        weights
    )

    # Benchmark forward evaluation
    forward_trial = @benchmark $loss_function($weights)

    # Benchmark full gradient computation
    gradient_trial = @benchmark HomeworkAD.gradient!(
        $loss_function,
        $grad_storage,
        $weights
    )

    forward_median = median(forward_trial)
    gradient_median = median(gradient_trial)

    forward_ms = forward_median.time / 1e6
    gradient_ms = gradient_median.time / 1e6

    forward_memory = forward_median.memory / 1024^2
    gradient_memory = gradient_median.memory / 1024^2

    forward_allocs = forward_median.allocs
    gradient_allocs = gradient_median.allocs

    ratio = gradient_ms / forward_ms

    @printf(
        "Forward:  %.4f ms | %.3f MiB | %d allocations\n",
        forward_ms, forward_memory, forward_allocs
    )

    @printf(
        "Gradient: %.4f ms | %.3f MiB | %d allocations\n",
        gradient_ms, gradient_memory, gradient_allocs
    )

    @printf("Gradient/forward ratio: %.2fx\n", ratio)

    return (
        d=d,
        d_ff=2*d,
        forward_ms=forward_ms,
        gradient_ms=gradient_ms,
        forward_memory=forward_memory,
        gradient_memory=gradient_memory,
        forward_allocs=forward_allocs,
        gradient_allocs=gradient_allocs,
        ratio=ratio
    )
end

# ============================================================
# 5. Run benchmarks
# ============================================================

results = [
    benchmark_dimension(d, example, trained_weights)
    for d in EMBEDDING_DIMS
]

# ============================================================
# 6. Final summary
# ============================================================

println("\n================ AD SCALING BENCHMARK ================")

@printf(
    "%5s %6s %12s %12s %10s %12s %12s\n",
    "d", "d_ff", "Forward ms", "Gradient ms",
    "Ratio", "Memory MiB", "Allocations"
)

for r in results
    @printf(
        "%5d %6d %12.4f %12.4f %10.2f %12.3f %12d\n",
        r.d,
        r.d_ff,
        r.forward_ms,
        r.gradient_ms,
        r.ratio,
        r.gradient_memory,
        r.gradient_allocs
    )
end

# ============================================================
# 7. Relative scaling
# ============================================================

println("\n================ RELATIVE SCALING ================")

baseline = first(results).gradient_ms

for r in results
    @printf(
        "d = %-2d | Gradient time = %.4f ms | Relative to d=8: %.2fx\n",
        r.d,
        r.gradient_ms,
        r.gradient_ms / baseline
    )
end


"""
Benchmarking Vectorized Automatic Differentiation

We benchmarked the computational performance of our custom vectorized reverse-mode automatic differentiation implementation using a representative validation position and the trained Transformer architecture.

The median execution time for the forward loss evaluation was 0.131 ms, compared with 0.368 ms for the complete gradient computation, corresponding to a slowdown factor of approximately 2.82.

The gradient computation allocated 1.218 MiB across 651 allocations, compared with 0.275 MiB and 78 allocations for the forward evaluation.

These results indicate that the custom AD implementation introduces a moderate computational overhead for the considered architecture. The additional cost arises from constructing the computation graph, storing intermediate quantities, propagating derivatives through the network, and copying the resulting gradients.

Although the measured performance is encouraging, these results concern a relatively small Transformer and do not establish scalability to larger architectures or comparative efficiency against established AD frameworks.

"""