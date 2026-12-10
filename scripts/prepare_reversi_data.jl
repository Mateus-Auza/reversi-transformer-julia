using HomeworkAD
using Reversi
using Serialization
using Random

# 1. Configuration

const WTHOR_YEAR = 2025
const TRAIN_FRACTION = 0.8
const DATA_SEED = 42


# 2. Move conversion

function wthor_to_position(move_string::AbstractString)

    @assert length(move_string) == 2

    col = Int(lowercase(move_string[1]) - 'a') + 1
    row = Int(move_string[2] - '0')

    @assert 1 <= row <= 8
    @assert 1 <= col <= 8

    return Reversi.Position(row, col)
end


# 3. Generate supervised examples

function game_to_examples(record)

    game = Reversi.ReversiGame()
    examples = NamedTuple[]

    for (step, move_string) in enumerate(record.moves)

        legal_moves = Reversi.valid_moves(game)

        # Handle forced passes.
        if lowercase(move_string) == "pass"
            @assert isempty(legal_moves) "Illegal pass at step $step"
            Reversi.pass!(game)
            continue
        end

        move = wthor_to_position(move_string)

        @assert move in legal_moves "Illegal move at step $step: $move"

        # Store the board before executing the recorded move.
        board = deepcopy(
            Reversi.board_to_matrix(game; flip_for_current=true)
        )

        current_player = game.current_player

        legal_tokens = [
            HomeworkAD.position_to_token(m)
            for m in legal_moves
        ]

        target = HomeworkAD.position_to_token(move)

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


# 4. Process and save games

function process_games(records, output_path)

    all_examples = NamedTuple[]

    for (i, record) in enumerate(records)

        game_examples = game_to_examples(record)
        append!(all_examples, game_examples)

        if i % 500 == 0
            println("Processed $i / $(length(records)) games")
        end
    end

    mkpath(dirname(output_path))
    serialize(output_path, all_examples)

    println("Saved $(length(all_examples)) examples to $output_path")

    return all_examples
end


# 5. Data preparation pipeline

function main()

    println("Downloading WTHOR $WTHOR_YEAR ...")

    path = download_wthor(WTHOR_YEAR)
    header, games = read_wthor_records(path)

    println("Games loaded: ", length(games))

    # Split by game to prevent positions from the same game
    # appearing in both training and validation datasets.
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


# 6. Board validation

function valid_board(board)

    if board isa AbstractMatrix
        return size(board) == (8, 8)
    end

    return length(board) == 8 &&
           all(length(row) == 8 for row in board)
end


# 7. Run pipeline and verify saved datasets

main()

train = deserialize("data/processed/train_board.jls")
val = deserialize("data/processed/val_board.jls")

println("Training: ", length(train))
println("Validation: ", length(val))

ex = train[1]

@assert valid_board(ex.board)

println("Dataset validation passed!")