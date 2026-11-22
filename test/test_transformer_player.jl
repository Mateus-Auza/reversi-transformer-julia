using Test
using HomeworkAD
import Reversi

@testset "Transformer Reversi player" begin
    checkpoint = joinpath(
        @__DIR__,
        "..",
        "checkpoints",
        "board_transformer_full_best.jls"
    )

    @test isfile(checkpoint)

    ai = HomeworkAD.load_transformer_player(checkpoint)

    @test ai isa HomeworkAD.TransformerPlayer
    @test ai isa HomeworkAD.Player

    game = Reversi.ReversiGame()

    move = Reversi.get_move(ai, game)

    @test move in Reversi.valid_moves(game)
end