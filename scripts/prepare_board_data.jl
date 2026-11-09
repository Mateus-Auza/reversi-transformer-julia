# prepare_board_data.jl
using HomeworkAD
using Reversi
using Serialization

# ============================================================
# BOARD-STATE DATASET PREPARATION
# ============================================================

const BOS_TOKEN = 66
const PASS_TOKEN = 65

# Convert move token into a Reversi.Position
function token_to_position(token::Int)
    @assert 1 <= token <= 64

    row = div(token - 1, 8) + 1
    col = mod(token - 1, 8) + 1

    return Reversi.Position(row, col)
end


# Replay one encoded game and collect training examples
function game_to_examples(tokens::Vector{Int})

    @assert !isempty(tokens)
    @assert first(tokens) == BOS_TOKEN

    game = Reversi.ReversiGame()

    examples = NamedTuple[]

    for (step, token) in enumerate(tokens[2:end])

        board = deepcopy(Reversi.board_to_matrix(game))

        current_player = game.current_player

        # Save the board BEFORE applying the move
        push!(examples, (
            board = board,
            current_player = current_player,
            target = token
        ))

        if token == PASS_TOKEN

            # A pass is legal only if no moves are available
            @assert isempty(Reversi.valid_moves(game))

            Reversi.pass!(game)

        else

            move = token_to_position(token)

            # Validate the recorded move
            legal_moves = Reversi.valid_moves(game)

            @assert move in legal_moves (
                "Illegal move at step $step: $move"
            )

            success = Reversi.make_move!(game, move)

            @assert success
        end
    end

    return examples
end


function prepare_dataset(input_path, output_path)

    games = deserialize(input_path)

    println("\nProcessing: ", input_path)
    println("Number of games: ", length(games))

    all_examples = NamedTuple[]

    for (i, tokens) in enumerate(games)

        examples = game_to_examples(tokens)

        append!(all_examples, examples)

        if i % 500 == 0
            println("Processed $i games")
        end
    end

    mkpath(dirname(output_path))

    serialize(output_path, all_examples)

    println("Generated examples: ", length(all_examples))
    println("Saved to: ", output_path)

    return all_examples
end


function main()

    train_examples = prepare_dataset(
        "data/processed/train_games.jls",
        "data/processed/train_board.jls"
    )

    val_examples = prepare_dataset(
        "data/processed/val_games.jls",
        "data/processed/val_board.jls"
    )

    println("\n================================")
    println("BOARD DATASET PREPARATION COMPLETE")
    println("================================")

    println("Training examples: ", length(train_examples))
    println("Validation examples: ", length(val_examples))

    println("\nFirst training example:")
    println("Current player: ", train_examples[1].current_player)
    println("Target token: ", train_examples[1].target)
    println("Board:")
    println(train_examples[1].board)
end

main()
