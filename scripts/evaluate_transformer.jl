# ============================================================
# EVALUATE_TRANSFORMER.JL
# ============================================================
# Evaluate the playing strength of the trained Transformer
# against baseline Reversi players using randomized openings
# and paired color assignments.
#
# Inference only: no gradient computation or weight updates.
# ============================================================

using HomeworkAD
using Reversi
using Random
using Printf
using CSV
using DataFrames

# ============================================================
# 1. Generate a randomized opening position
# ============================================================
# Randomized openings introduce diversity and prevent
# deterministic players from repeatedly playing identical games.

function random_opening(rng; n_moves=8)

    # Initialize the standard Reversi board.
    game = Reversi.ReversiGame()

    for _ in 1:n_moves

        moves = Reversi.valid_moves(game)

        # Stop opening generation if no legal move is available.
        isempty(moves) && break

        # Select a random legal move using the supplied RNG.
        move = rand(rng, moves)

        # Update the game state in place and verify move success.
        @assert Reversi.make_move!(game, move)
    end

    return game
end



# ============================================================
# 2. Evaluate the Transformer against one opponent
# ============================================================
# Paired experimental design:
# For each randomized opening, play two games:
#   - Transformer as Black, opponent as White.
#   - Transformer as White, opponent as Black.
#
# This controls for opening and color-specific advantages.
# Total number of games = 2 * n_openings.

function evaluate_opponent(
    transformer,
    opponent,
    name;
    n_openings=50,
    n_opening_moves=8,
    seed=42
)

    # Reproducible opening generation across opponents.
    # This does not necessarily control opponent randomness.
    rng = MersenneTwister(seed)

    # Overall outcomes from the Transformer's perspective.
    wins = 0
    draws = 0
    losses = 0

    # Color-specific outcomes.
    black_wins = 0
    white_wins = 0
    black_draws = 0
    white_draws = 0

    println("\nEvaluating against: ", name)


    # --------------------------------------------------------
    # 3.1. Generate openings and play paired games
    # --------------------------------------------------------

    for i in 1:n_openings

        # Generate one randomized starting configuration.
        opening = random_opening(
            rng;
            n_moves=n_opening_moves
        )

        # Play two games with swapped color assignments.
        for transformer_is_black in (true, false)

            # Preserve the original opening because game_loop!
            # modifies the game state in place.
            game = deepcopy(opening)

            # Map each color to its corresponding player.
            # Both players belong to the Reversi.Player hierarchy.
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

            # Play the complete game from the randomized opening.
            #
            # Through multiple dispatch, Reversi.get_move()
            # automatically calls the appropriate strategy:
            #   - Transformer: learned logits + greedy argmax.
            #   - Opponent: corresponding baseline strategy.
            Reversi.game_loop!(game, players)

            # Determine the winning color.
            winner = Reversi.get_winner(game)
            # Identify the color assigned to the Transformer.
            transformer_color = transformer_is_black ?
                Reversi.BLACK : Reversi.WHITE


            # ------------------------------------------------
            # 3.2. Record the game outcome
            # ------------------------------------------------
            # Update overall and color-specific counters.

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

        # Display progress every 10 completed openings.
        if i % 10 == 0
            @printf(
                "Completed %d/%d openings\n",
                i,
                n_openings
            )
        end
    end


    # --------------------------------------------------------
    # 3.3. Compute evaluation metrics
    # --------------------------------------------------------

    n_games = 2 * n_openings

    # Win rate: proportion of games won.
    win_rate = 100 * wins / n_games

    # Score rate: win = 1, draw = 0.5, loss = 0.
    # A score above 50% indicates better aggregate performance
    # than the opponent under this scoring system.
    score_rate = 100 * (wins + 0.5 * draws) / n_games

    # Each color is played exactly once per opening.
    # Therefore, the denominator is n_openings.
    black_score = 100 * (
        black_wins + 0.5 * black_draws
    ) / n_openings

    white_score = 100 * (
        white_wins + 0.5 * white_draws
    ) / n_openings

    # Overall score = (black_score + white_score) / 2.


    # --------------------------------------------------------
    # 3.4. Display evaluation results
    # --------------------------------------------------------

    println("\n===== ", name, " =====")

    @printf(
        "Wins: %d | Draws: %d | Losses: %d\n",
        wins, draws, losses
    )

    @printf("Win rate: %.2f%%\n", win_rate)
    @printf("Score rate: %.2f%%\n", score_rate)

    @printf("Score as Black: %.2f%%\n", black_score)
    @printf("Score as White: %.2f%%\n", white_score)


    # Return a NamedTuple for aggregation in main().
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

    # --------------------------------------------------------
    # 4.1. Load the trained Transformer
    # --------------------------------------------------------
    # Deserialize the checkpoint and construct a
    # Player  containing the trained weights.

    transformer = HomeworkAD.Player()
    # --------------------------------------------------------
    # 4.2. Define baseline opponents
    # --------------------------------------------------------
    # Each tuple contains:
    # (opponent name, player object, number of openings).
    #
    # Random:    random legal move.
    # Greedy:    maximize immediate piece gain.
    # Corner:    prioritize corner positions.
    # Heuristic: handcrafted evaluation strategy.
    # Mobility:  prioritize available legal moves.
    # Minimax-3: game-tree search with depth 3.
    # MCTS-100:  Monte Carlo Tree Search with 100 iterations.
    #
    # Fewer openings are used for search-based opponents
    # to limit computational cost.
    #
    # Total evaluation: 5 * 100 + 2 * 20 = 540 games.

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


    # --------------------------------------------------------
    # 4.3. Evaluate against all opponents
    # --------------------------------------------------------

    for (name, opponent, n_openings) in opponents

        # The same seed ensures comparable opening sequences
        # across opponents.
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


    # --------------------------------------------------------
    # 4.4. Display the final comparison table
    # --------------------------------------------------------
    # Report score rates rather than win rates in the summary
    # to account for draws.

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


# ============================================================
# 5. Execute and save evaluation results
# ============================================================

results = main()

mkpath("outputs")

evaluation = DataFrame(results)

CSV.write(
    "outputs/transformer_evaluation.csv",
    evaluation
)

println("\nEvaluation results saved successfully.")