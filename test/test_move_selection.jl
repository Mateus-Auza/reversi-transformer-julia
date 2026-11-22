
using HomeworkAD
using Reversi
using Test

@testset "Transformer move selection" begin

    checkpoint_path = joinpath(
        @__DIR__,
        "..",
        "checkpoints",
        "board_transformer_best.jls"
    )

    @test isfile(checkpoint_path)

    if isfile(checkpoint_path)
        player = HomeworkAD.load_transformer_player(checkpoint_path)

        @test player isa HomeworkAD.TransformerPlayer

        # Create a Reversi game
        game = Reversi.ReversiGame()

        # Get legal moves
        legal_moves = Reversi.valid_moves(game)

        @test !isempty(legal_moves)

        # Select a move using the transformer
        selected_move = Reversi.get_move(player, game)

        println("Legal moves: ", legal_moves)
        println("Selected move: ", selected_move)

        # The selected move must be legal
        @test selected_move in legal_moves
    end
end

