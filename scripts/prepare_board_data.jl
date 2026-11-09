# prepare_board_data.jl
using HomeworkAD
using Reversi
using Serialization
using Random

# ============================================================
# BOARD-STATE DATASET PREPARATION
# WTHOR -> Board states -> Supervised examples
# ============================================================

const WTHOR_YEAR = 2025
const TRAIN_FRACTION = 0.8
const DATA_SEED = 42

# ------------------------------------------------------------
# 1. Convert positions into tokens (1,...,64)
# ------------------------------------------------------------

function position_to_token(move)
    return (move.row - 1) * 8 + move.col
end

# Convert WTHOR move string, e.g. "f5", into Position(5,6)
function wthor_to_position(move_string::AbstractString)
    @assert length(move_string) == 2

    col = Int(lowercase(move_string[1]) - 'a') + 1
    row = Int(move_string[2] - '0')

    @assert 1 <= row <= 8
    @assert 1 <= col <= 8

    return Reversi.Position(row, col)
end

# ------------------------------------------------------------
# 2. Replay one WTHOR game
# ------------------------------------------------------------

function game_to_examples(record)

    game = Reversi.ReversiGame()
    examples = NamedTuple[]

    for (step, move_string) in enumerate(record.moves)

        legal_moves = Reversi.valid_moves(game)

        # Forced pass: update game, but do not save example
        if lowercase(move_string) == "pass"

            @assert isempty(legal_moves) "Illegal pass at step $step"

            Reversi.pass!(game)
            continue
        end

        # Convert recorded move
        move = wthor_to_position(move_string)

        @assert move in legal_moves "Illegal move at step $step: $move"

        # Save position before playing the move
        board = deepcopy(Reversi.board_to_matrix(game))
        current_player = game.current_player

        legal_tokens = [
            position_to_token(m) for m in legal_moves
        ]

        target = position_to_token(move)

        @assert target in legal_tokens

        push!(examples, (
            board = board,
            current_player = current_player,
            target = target,
            legal_tokens = legal_tokens
        ))

        success = Reversi.make_move!(game, move)
        @assert success
    end

    return examples
end

# ------------------------------------------------------------
# 3. Process games
# ------------------------------------------------------------

function process_games(records, output_path)

    all_examples = NamedTuple[]

    for (i, record) in enumerate(records)

        append!(all_examples, game_to_examples(record))

        if i % 500 == 0
            println("Processed $i / $(length(records)) games")
        end
    end

    mkpath(dirname(output_path))
    serialize(output_path, all_examples)

    println("Saved $(length(all_examples)) examples to $output_path")

    return all_examples
end

# ------------------------------------------------------------
# 4. Main
# ------------------------------------------------------------

function main()

    println("Downloading WTHOR $WTHOR_YEAR ...")

    path = download_wthor(WTHOR_YEAR)
    header, games = read_wthor_records(path)

    println("Games loaded: ", length(games))

    # Split by game to avoid leakage between positions
    rng = MersenneTwister(DATA_SEED)
    indices = randperm(rng, length(games))

    n_train = floor(Int, TRAIN_FRACTION * length(games))

    train_games = games[indices[1:n_train]]
    val_games = games[indices[n_train+1:end]]

    println("Training games: ", length(train_games))
    println("Validation games: ", length(val_games))

    train_examples = process_games(
        train_games,
        "data/processed/train_board.jls"
    )

    val_examples = process_games(
        val_games,
        "data/processed/val_board.jls"
    )

    println("\n================================")
    println("BOARD DATASET PREPARATION COMPLETE")
    println("================================")

    println("Training examples: ", length(train_examples))
    println("Validation examples: ", length(val_examples))

    if !isempty(train_examples)
        ex = train_examples[1]

        println("\nFirst example:")
        println("Current player: ", ex.current_player)
        println("Target: ", ex.target)
        println("Legal tokens: ", ex.legal_tokens)
        println("Board:")
        println(ex.board)
    end
end

main()

# Verify dataset

using Serialization

train = deserialize("data/processed/train_board.jls")
val = deserialize("data/processed/val_board.jls")

println("Training examples: ", length(train))
println("Validation examples: ", length(val))

ex = train[1]

@assert length(ex.board) == 8
@assert all(length(row) == 8 for row in ex.board)
@assert ex.current_player in (-1, 1)
@assert 1 <= ex.target <= 64
@assert ex.target in ex.legal_tokens

println("Dataset validation passed!")


using Serialization

train = deserialize("data/processed/train_board.jls")
val = deserialize("data/processed/val_board.jls")

println("Training: ", length(train))
println("Validation: ", length(val))

ex = train[1]

@assert length(ex.board) == 8
@assert all(length(row) == 8 for row in ex.board)
@assert ex.current_player in (-1, 1)
@assert 1 <= ex.target <= 64
@assert ex.target in ex.legal_tokens

println("Dataset validation passed!")
