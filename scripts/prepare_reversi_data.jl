
# ============================================================
# prepare_board_data.jl
#
# PURPOSE:
# Convert recorded WTHOR Reversi games into a supervised
# learning dataset for training our board-state Transformer.
#
# PIPELINE:
# 1. Download and read WTHOR games.
# 2. Split games into training and validation sets.
# 3. Replay each game move by move.
# 4. Save the board state before each legal move.
# 5. Convert the played move into a target token.
# 6. Save the resulting datasets to disk.
# 7. Verify that the saved datasets are valid.
#
# Each supervised example contains:
#
#   board          : 8x8 matrix representing the board
#   current_player : player whose turn it is
#   target         : token (1,...,64) of the played move
#   legal_tokens   : tokens of all legal moves
#
# ============================================================

using HomeworkAD
using Reversi
using Serialization
using Random


# ============================================================
# 1. CONFIGURATION
# ============================================================

const WTHOR_YEAR = 2025

# 80% of games for training, 20% for validation.
const TRAIN_FRACTION = 0.8

# Fixed random seed for reproducible train/validation splits.
const DATA_SEED = 42


# ============================================================
# 2. CONVERT WTHOR MOVES INTO REVERSI POSITIONS
# ============================================================

"""
    wthor_to_position(move_string)

Convert a WTHOR move such as "f5" into a Reversi.Position.

WTHOR notation:
    - Letter a,...,h identifies the column.
    - Number 1,...,8 identifies the row.

Example:
    "f5" -> Reversi.Position(5, 6)
"""
function wthor_to_position(move_string::AbstractString)

    # A regular move must contain exactly two characters.
    @assert length(move_string) == 2

    # Convert the column letter into an integer from 1 to 8.
    #
    # Example:
    # 'a' -> 1
    # 'b' -> 2
    # 'f' -> 6
    col = Int(lowercase(move_string[1]) - 'a') + 1

    # Convert the row character into an integer.
    #
    # Example:
    # '5' -> 5
    row = Int(move_string[2] - '0')

    # Check that the coordinates are inside the board.
    @assert 1 <= row <= 8
    @assert 1 <= col <= 8

    return Reversi.Position(row, col)
end


# ============================================================
# 3. CONVERT ONE GAME INTO SUPERVISED EXAMPLES
# ============================================================

"""
    game_to_examples(record)

Replay one WTHOR game and create supervised examples.

For each recorded move:

    1. Find all legal moves.
    2. Handle forced passes.
    3. Convert the recorded move into a Reversi.Position.
    4. Check that the move is legal.
    5. Save the board BEFORE playing the move.
    6. Convert the move into a target token.
    7. Execute the move to reach the next board state.

Important:
    The board must be saved before executing the move,
    because the Transformer is trained to predict the
    move that should be played from the current position.

Forced passes are executed but are not saved as examples.
"""
function game_to_examples(record)

    # Start from the standard initial Reversi position.
    game = Reversi.ReversiGame()

    # Store all supervised examples generated from this game.
    examples = NamedTuple[]

    # Replay the moves in their original order.
    for (step, move_string) in enumerate(record.moves)

        # Find the legal moves for the current player.
        legal_moves = Reversi.valid_moves(game)


        # ----------------------------------------------------
        # 3.1. HANDLE FORCED PASSES
        # ----------------------------------------------------

        if lowercase(move_string) == "pass"

            # Passing is only legal when no move is available.
            @assert isempty(legal_moves) "Illegal pass at step $step"

            # Change the player without placing a disc.
            Reversi.pass!(game)

            # Do not create a training example for a pass.
            continue
        end


        # ----------------------------------------------------
        # 3.2. CONVERT AND VALIDATE THE RECORDED MOVE
        # ----------------------------------------------------

        # Example: "f5" -> Position(5, 6)
        move = wthor_to_position(move_string)

        # The recorded move must be legal in this position.
        @assert move in legal_moves "Illegal move at step $step: $move"


        # ----------------------------------------------------
        # 3.3. SAVE THE CURRENT BOARD STATE
        # ----------------------------------------------------

        # Convert the current game board into a matrix.
        #
        # deepcopy ensures the stored example is independent
        # of later modifications to the game state.
        board = deepcopy(
            Reversi.board_to_matrix(game; flip_for_current=true)
            )
        # Identify the player who must make the next move.
        current_player = game.current_player


        # ----------------------------------------------------
        # 3.4. CONVERT LEGAL MOVES INTO TOKENS
        # ----------------------------------------------------

        # The Transformer predicts one of 64 board positions.
        #
        # position_to_token converts a Reversi.Position
        # into its corresponding integer token (1,...,64).
        legal_tokens = [
            HomeworkAD.position_to_token(m)
            for m in legal_moves
        ]


        # ----------------------------------------------------
        # 3.5. DEFINE THE TARGET MOVE
        # ----------------------------------------------------

        # The target is the move actually played in WTHOR.
        target = HomeworkAD.position_to_token(move)

        # The target must be one of the legal moves.
        @assert target in legal_tokens


        # ----------------------------------------------------
        # 3.6. CREATE THE SUPERVISED EXAMPLE
        # ----------------------------------------------------

        # Each example teaches the Transformer:
        #
        # Given:
        #   - Current board
        #   - Current player
        #   - Legal moves
        #
        # Predict:
        #   - The move played in the recorded game
        push!(examples, (
            board = board,
            current_player = current_player,
            target = target,
            legal_tokens = legal_tokens
        ))


        # ----------------------------------------------------
        # 3.7. PLAY THE MOVE
        # ----------------------------------------------------

        # Update the game to the next board position.
        success = Reversi.make_move!(game, move)

        # Confirm that the move was executed successfully.
        @assert success
    end

    return examples
end


# ============================================================
# 4. PROCESS A COLLECTION OF GAMES
# ============================================================

"""
    process_games(records, output_path)

Convert multiple WTHOR games into one supervised dataset.

All examples from all games are combined into a single
vector and saved using Julia's Serialization module.

Returns the generated examples.
"""
function process_games(records, output_path)

    # Dataset containing examples from every game.
    all_examples = NamedTuple[]

    for (i, record) in enumerate(records)

        # Convert the current game into supervised examples.
        game_examples = game_to_examples(record)

        # Append these examples to the complete dataset.
        append!(all_examples, game_examples)

        # Display progress every 500 games.
        if i % 500 == 0
            println("Processed $i / $(length(records)) games")
        end
    end

    # Create the output directory if it does not exist.
    mkpath(dirname(output_path))

    # Save the complete dataset to disk.
    serialize(output_path, all_examples)

    println("Saved $(length(all_examples)) examples to $output_path")

    return all_examples
end


# ============================================================
# 5. MAIN DATA PREPARATION PIPELINE
# ============================================================

function main()

    # --------------------------------------------------------
    # 5.1. DOWNLOAD AND READ WTHOR GAMES
    # --------------------------------------------------------

    println("Downloading WTHOR $WTHOR_YEAR ...")

    path = download_wthor(WTHOR_YEAR)

    # Read the game records from the downloaded file.
    header, games = read_wthor_records(path)

    println("Games loaded: ", length(games))


    # --------------------------------------------------------
    # 5.2. SPLIT GAMES INTO TRAINING AND VALIDATION
    # --------------------------------------------------------

    # Use a fixed random seed for reproducibility.
    rng = MersenneTwister(DATA_SEED)

    # Generate a random permutation of game indices.
    indices = randperm(rng, length(games))

    # Number of games assigned to training.
    n_train = floor(Int, TRAIN_FRACTION * length(games))

    # Select training and validation games.
    train_games = games[indices[1:n_train]]
    val_games = games[indices[n_train+1:end]]

    # IMPORTANT:
    # We split by GAME, not by individual board position.
    #
    # This prevents positions from the same recorded game
    # from appearing in both training and validation.
    #
    # It avoids this particular form of data leakage.

    println("Training games: ", length(train_games))
    println("Validation games: ", length(val_games))


    # --------------------------------------------------------
    # 5.3. GENERATE TRAINING DATASET
    # --------------------------------------------------------

    train_examples = process_games(
        train_games,
        "data/processed/train_board.jls"
    )


    # --------------------------------------------------------
    # 5.4. GENERATE VALIDATION DATASET
    # --------------------------------------------------------

    val_examples = process_games(
        val_games,
        "data/processed/val_board.jls"
    )


    # --------------------------------------------------------
    # 5.5. PRINT DATASET SUMMARY
    # --------------------------------------------------------

    println("\n================================")
    println("BOARD DATASET PREPARATION COMPLETE")
    println("================================")

    println("Training examples: ", length(train_examples))
    println("Validation examples: ", length(val_examples))


    # --------------------------------------------------------
    # 5.6. DISPLAY ONE TRAINING EXAMPLE
    # --------------------------------------------------------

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


# ============================================================
# 6. VALIDATE THE GENERATED DATASET
# ============================================================

"""
    valid_board(board)

Check that a board has an 8x8 structure.

Supports:
    - An 8x8 matrix.
    - A collection of 8 rows, each containing 8 elements.
"""
function valid_board(board)

    if board isa AbstractMatrix
        return size(board) == (8, 8)
    end

    return length(board) == 8 &&
           all(length(row) == 8 for row in board)
end


# ============================================================
# 7. RUN DATA PREPARATION
# ============================================================

main()


# ============================================================
# 8. RELOAD AND VERIFY THE SAVED DATASETS
# ============================================================

# Read the serialized training and validation examples.
train = deserialize("data/processed/train_board.jls")
val = deserialize("data/processed/val_board.jls")

println("Training: ", length(train))
println("Validation: ", length(val))

# Inspect the first training example.
ex = train[1]

# Verify that its board has the expected dimensions.
@assert valid_board(ex.board)

println("Dataset validation passed!")
