# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT
# test_reversi.jl


import SafeTensors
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

    # 1. Check checkpoint exists
    @test isfile(checkpoint)

    # 2. Explicit checkpoint loading
    ai = HomeworkAD.load_transformer_player(checkpoint)

    @test ai isa HomeworkAD.TransformerPlayer
    @test ai isa Reversi.Player

    # 3. Automatic tournament initialization
    tournament_ai = HomeworkAD.Player()

    @test tournament_ai isa HomeworkAD.TransformerPlayer
    @test tournament_ai isa Reversi.Player

    # 4. Test legal move selection
    game = Reversi.ReversiGame()

    move = Reversi.get_move(tournament_ai, game)

    @test move in Reversi.valid_moves(game)

    # 5. Test a complete game
    winner = Reversi.play_game(
        tournament_ai,
        Reversi.RandomPlayer();
        verbose=false
    )

    @test winner in (
        Reversi.BLACK,
        Reversi.WHITE,
        Reversi.EMPTY
    )

end
