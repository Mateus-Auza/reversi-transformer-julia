"""
using HomeworkAD
using Reversi
using Random
using Printf

# --------------------------------------------------
# Random legal-move baseline
# --------------------------------------------------

if !isdefined(@__MODULE__, :RandomLegalPlayer)
    struct RandomLegalPlayer <: Reversi.Player end
end

function Reversi.get_move(
    ::RandomLegalPlayer,
    game::Reversi.ReversiGame
)
    moves = Reversi.valid_moves(game)
    isempty(moves) && return nothing
    return rand(moves)
end

# --------------------------------------------------
# Evaluate against one opponent
# --------------------------------------------------

function evaluate_opponent(
    transformer,
    opponent,
    opponent_name;
    n_games=100
)
    wins = 0
    draws = 0
    losses = 0

    black_wins = 0
    white_wins = 0

    println("\nEvaluating against: ", opponent_name)

    for i in 1:n_games
        transformer_is_black = isodd(i)

        if transformer_is_black
            winner = Reversi.play_game(
                transformer,
                opponent;
                verbose=false
            )
            transformer_color = Reversi.BLACK
        else
            winner = Reversi.play_game(
                opponent,
                transformer;
                verbose=false
            )
            transformer_color = Reversi.WHITE
        end

        if winner == Reversi.EMPTY
            draws += 1
        elseif winner == transformer_color
            wins += 1

            if transformer_is_black
                black_wins += 1
            else
                white_wins += 1
            end
        else
            losses += 1
        end

        if i % 20 == 0
            @printf("Completed %d/%d games\n", i, n_games)
        end
    end

    win_rate = 100 * wins / n_games
    score_rate = 100 * (wins + 0.5 * draws) / n_games

    println("\n===== ", opponent_name, " =====")
    println("Wins: ", wins)
    println("Draws: ", draws)
    println("Losses: ", losses)

    @printf("Win rate: %.2f%%\n", win_rate)
    @printf("Score rate: %.2f%%\n", score_rate)

    n_black = cld(n_games, 2)
    n_white = fld(n_games, 2)

    @printf(
        "Win rate as Black: %.2f%%\n",
        100 * black_wins / n_black
    )

    if n_white > 0
        @printf(
            "Win rate as White: %.2f%%\n",
            100 * white_wins / n_white
        )
    end

    return (
        opponent=opponent_name,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=win_rate,
        score_rate=score_rate
    )
end

# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

function main()
    transformer = HomeworkAD.load_transformer_player(
        "checkpoints/board_transformer_full_best.jls"
    )

    opponents = [
        ("Random", RandomLegalPlayer()),
        ("Greedy", Reversi.GreedyPlayer()),
        ("Corner", Reversi.CornerPlayer()),
        ("Heuristic", Reversi.HeuristicPlayer())
    ]

    results = []

    for (name, opponent) in opponents
        result = evaluate_opponent(
            transformer,
            opponent,
            name;
            n_games=100
        )
        push!(results, result)
    end

    println("\n========== FINAL SUMMARY ==========")

    @printf(
        "%-12s %6s %6s %6s %10s\n",
        "Opponent", "Wins", "Draws", "Losses", "Win rate"
    )

    for r in results
        @printf(
            "%-12s %6d %6d %6d %9.2f%%\n",
            r.opponent,
            r.wins,
            r.draws,
            r.losses,
            r.win_rate
        )
    end

    return results
end

results = main()
"""


using HomeworkAD
using Reversi
using Random
using Printf
using Statistics

# ============================================================
# 1. Generate a randomized opening position
# ============================================================

function random_opening(rng; n_moves=8)
    game = Reversi.ReversiGame()

    for _ in 1:n_moves
        moves = Reversi.valid_moves(game)

        # For short openings, passes are unusual.
        # Stop if no legal move is available.
        isempty(moves) && break

        move = rand(rng, moves)
        @assert Reversi.make_move!(game, move)
    end

    return game
end

# ============================================================
# 2. Determine the winner of a finished game
# ============================================================

function game_winner(game)
    black_count = count_ones(game.black)
    white_count = count_ones(game.white)

    if black_count > white_count
        return Reversi.BLACK
    elseif white_count > black_count
        return Reversi.WHITE
    else
        return Reversi.EMPTY
    end
end

# ============================================================
# 3. Evaluate Transformer against one opponent
# ============================================================

function evaluate_opponent(
    transformer,
    opponent,
    name;
    n_openings=50,
    n_opening_moves=8,
    seed=42
)
    rng = MersenneTwister(seed)

    wins = 0
    draws = 0
    losses = 0

    black_wins = 0
    white_wins = 0
    black_draws = 0
    white_draws = 0

    println("\nEvaluating against: ", name)

    for i in 1:n_openings

        # Generate one starting position
        opening = random_opening(
            rng;
            n_moves=n_opening_moves
        )

        # Play from this opening with both color assignments
        for transformer_is_black in (true, false)

            game = deepcopy(opening)

            players = if transformer_is_black
                Dict{Int64, Reversi.Player}(
                    Reversi.BLACK => transformer,
                    Reversi.WHITE => opponent
                )
            else
                Dict{Int64, Reversi.Player}(
                    Reversi.BLACK => opponent,
                    Reversi.WHITE => transformer
                )
            end

            finished = Reversi.game_loop!(game, players)

            winner = game_winner(finished)

            transformer_color = transformer_is_black ?
                Reversi.BLACK : Reversi.WHITE

            if winner == Reversi.EMPTY
                draws += 1

                if transformer_is_black
                    black_draws += 1
                else
                    white_draws += 1
                end

            elseif winner == transformer_color
                wins += 1

                if transformer_is_black
                    black_wins += 1
                else
                    white_wins += 1
                end

            else
                losses += 1
            end
        end

        if i % 10 == 0
            @printf(
                "Completed %d/%d openings\n",
                i,
                n_openings
            )
        end
    end

    n_games = 2 * n_openings

    win_rate = 100 * wins / n_games
    score_rate = 100 * (wins + 0.5 * draws) / n_games

    black_score = 100 * (
        black_wins + 0.5 * black_draws
    ) / n_openings

    white_score = 100 * (
        white_wins + 0.5 * white_draws
    ) / n_openings

    println("\n===== ", name, " =====")

    @printf(
        "Wins: %d | Draws: %d | Losses: %d\n",
        wins, draws, losses
    )

    @printf("Win rate: %.2f%%\n", win_rate)
    @printf("Score rate: %.2f%%\n", score_rate)

    @printf("Score as Black: %.2f%%\n", black_score)
    @printf("Score as White: %.2f%%\n", white_score)

    return (
        opponent=name,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=win_rate,
        score_rate=score_rate,
        black_score=black_score,
        white_score=white_score
    )
end

# ============================================================
# 4. Main evaluation
# ============================================================

function main()
    transformer = HomeworkAD.load_transformer_player(
        "checkpoints/board_transformer_full_best.jls"
    )

    opponents = [
        ("Random", Reversi.RandomPlayer(), 50),
        ("Greedy", Reversi.GreedyPlayer(), 50),
        ("Corner", Reversi.CornerPlayer(), 50),
        ("Heuristic", Reversi.HeuristicPlayer(), 50),
        ("Mobility", Reversi.MobilityPlayer(), 50),
        ("Minimax-3", Reversi.MinimaxPlayer(3), 10),
        ("MCTS-100", Reversi.MCTSPlayer(100), 10)
    ]

    results = []

    for (name, opponent, n_openings) in opponents

        result = evaluate_opponent(
            transformer,
            opponent,
            name;
            n_openings=n_openings,
            n_opening_moves=8,
            seed=42
        )

        push!(results, result)
    end

    println("\n================ FINAL SUMMARY ================")

    @printf(
        "%-12s %5s %5s %5s %8s %8s %8s\n",
        "Opponent", "Wins", "Draws", "Loss", "Score%",
        "Black%", "White%"
    )

    for r in results
        @printf(
            "%-12s %5d %5d %5d %8.1f %8.1f %8.1f\n",
            r.opponent,
            r.wins,
            r.draws,
            r.losses,
            r.score_rate,
            r.black_score,
            r.white_score
        )
    end

    return results
end

results = main()


