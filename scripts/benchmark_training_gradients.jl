
using HomeworkAD
using Serialization
using Random
using Printf
using Statistics

function main()

    rng = MersenneTwister(42)

    d = 16
    d_ff = 32
    n_benchmark = 1000

    examples = deserialize(
        "data/processed/train_board.jls"
    )

    weights = Flatten(
        0.1 .* randn(rng, 4, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d),
        0.1 .* randn(rng, d, d_ff),
        0.1 .* randn(rng, d_ff, d),
        0.1 .* randn(rng, d, 1)
    )

    println("Warming up Julia...")

    for i in 1:20
        ex = examples[i]

        HomeworkAD.gradient(
            w -> HomeworkAD.board_state_loss(w, ex),
            weights
        )
    end

    GC.gc()

    println("Benchmarking $n_benchmark gradients...")

    elapsed = @elapsed begin

        for i in 1:n_benchmark
            ex = examples[i]

            HomeworkAD.gradient(
                w -> HomeworkAD.board_state_loss(w, ex),
                weights
            )
        end
    end

    seconds_per_gradient = elapsed / n_benchmark

    println("\n================================")
    println("BOARD TRANSFORMER BENCHMARK")
    println("================================")

    @printf(
        "Total benchmark time: %.3f seconds\n",
        elapsed
    )

    @printf(
        "Average gradient time: %.6f seconds\n",
        seconds_per_gradient
    )

    @printf(
        "Gradients per second: %.2f\n",
        1 / seconds_per_gradient
    )

    @printf(
        "Estimated full epoch: %.2f minutes\n",
        seconds_per_gradient * length(examples) / 60
    )

    @printf(
        "Estimated 10 epochs: %.2f hours\n",
        seconds_per_gradient * length(examples) * 10 / 3600
    )
end

main()
