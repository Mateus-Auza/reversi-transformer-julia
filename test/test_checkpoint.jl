
using HomeworkAD
using Serialization
using Test

@testset "Board transformer checkpoint" begin

    checkpoint_path = joinpath(
        @__DIR__, "..", "checkpoints",
        "board_transformer_best.jls"
    )

    @test isfile(checkpoint_path)

    if isfile(checkpoint_path)
        checkpoint = deserialize(checkpoint_path)

        # Check checkpoint metadata
        @test hasproperty(checkpoint, :weights)
        @test hasproperty(checkpoint, :epoch)
        @test hasproperty(checkpoint, :val_loss)
        @test hasproperty(checkpoint, :val_accuracy)

        @test checkpoint.weights isa HomeworkAD.Flatten
        @test length(checkpoint.weights.components) == 7

        # Check parameter dimensions
        expected_shapes = [
            (4, 16),
            (16, 16),
            (16, 16),
            (16, 16),
            (16, 32),
            (32, 16),
            (16, 1)
        ]

        @test size.(checkpoint.weights.components) == expected_shapes

        # Load using the actual player interface
        player = HomeworkAD.load_transformer_player(checkpoint_path)

        @test player isa HomeworkAD.TransformerPlayer

        # Verify that the loader preserves all weights
        for k in eachindex(checkpoint.weights.components)
            @test player.weights.components[k] ==
                  checkpoint.weights.components[k]
        end

        # Verify checkpoint metadata
        @test checkpoint.epoch >= 1
        @test isfinite(checkpoint.val_loss)
        @test 0 <= checkpoint.val_accuracy <= 1

        println("Checkpoint loaded and verified!")
    end
end

