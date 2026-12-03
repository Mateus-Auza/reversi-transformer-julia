import Reversi
import Serialization


# ============================================================
# 1. Board position to token conversion
# ============================================================

# Convert a move's (row, column) coordinates on the 8 × 8
# Reversi board into a token index between 1 and 64.
#
# The token ordering is row-major:
#   (1, 1) -> 1
#   (1, 8) -> 8
#   (2, 1) -> 9
#   (8, 8) -> 64
#
# This mapping must be consistent with the token ordering
# used during Transformer training.

function position_to_token(move)
    return (move.row - 1) * 8 + move.col
end


# ============================================================
# 2. Transformer player definition
# ============================================================

# Define a custom player compatible with the Reversi game engine.
#
# TransformerPlayer is a subtype of Reversi.Player, allowing
# the game engine to interact with it through its player interface.
#
# W is a generic type parameter representing the type of the
# trained Transformer weights.
#
# The player stores the learned parameters, which remain fixed
# during inference and tournament games.

struct TransformerPlayer{W} <: Reversi.Player
    weights::W
end


# ============================================================
# 3. Load trained Transformer weights
# ============================================================

# Load a previously saved training checkpoint and construct
# a TransformerPlayer using the learned model parameters.
#
# Serialization.deserialize reconstructs the Julia object
# stored in the checkpoint file.
#
# Only the trained weights are required to play games.
# No training or parameter optimization is performed here.

function load_transformer_player(path)

    checkpoint = Serialization.deserialize(path)

    return TransformerPlayer(checkpoint.weights)
end


# ============================================================
# 4. Transformer move selection (inference)
# ============================================================

# Extend the Reversi.get_move function for TransformerPlayer.
#
# Julia's multiple dispatch ensures that this implementation
# is called whenever the game engine requests a move from
# a TransformerPlayer.
#
# Inputs:
#   player : Transformer player containing the trained weights
#   game   : Current Reversi game state
#
# Output:
#   The highest-scoring legal move, or nothing if no legal
#   move is available.

function Reversi.get_move(
    player::TransformerPlayer,
    game::Reversi.ReversiGame
)

    # --------------------------------------------------------
    # Step 1: Identify all legal moves
    # --------------------------------------------------------

    # Retrieve the moves allowed by the Reversi game rules
    # for the current player.

    moves = Reversi.valid_moves(game)

    # If no legal move exists, return nothing.
    # This allows the game engine to handle the passing turn.

    isempty(moves) && return nothing


    # --------------------------------------------------------
    # Step 2: Extract the current game state
    # --------------------------------------------------------

    # Convert the internal game representation into an
    # 8 × 8 board matrix.
    #
    # Keep the original board representation rather than
    # flipping it according to the current player's perspective.
    #
    # The current player is passed separately to the Transformer.

    board = Reversi.board_to_matrix(
        game;
        flip_for_current=false
    )

    # Identify whose turn it is.

    current_player = game.current_player


    # --------------------------------------------------------
    # Step 3: Transformer forward propagation
    # --------------------------------------------------------

    # Perform a forward pass through the trained Transformer.
    #
    # The model receives:
    #   - The current board configuration
    #   - The current player
    #   - The previously learned Transformer weights
    #
    # The output contains 64 logits, one for each board position.
    #
    # A higher logit indicates a stronger model preference
    # for the corresponding move.
    #
    # No gradients or weight updates are computed.

    logits = board_transformer(
        board,
        current_player,
        player.weights
    )

    # Convert the output into a one-dimensional vector
    # of 64 scores for easier indexing.

    scores = vec(logits)


    # --------------------------------------------------------
    # Step 4: Convert legal moves into token indices
    # --------------------------------------------------------

    # Convert each legal move from board coordinates
    # into its corresponding Transformer token.
    #
    # Example:
    #   Legal moves:  [(3,4), (4,3), (5,6), (6,5)]
    #   Legal tokens: [20, 27, 38, 45]
    #
    # This allows us to access only the logits associated
    # with legal board positions.

    legal_tokens = [
        position_to_token(move)
        for move in moves
    ]


    # --------------------------------------------------------
    # Step 5: Select the highest-scoring legal move
    # --------------------------------------------------------

    # Restrict the Transformer scores to legal moves.
    #
    # Example:
    #   scores[legal_tokens] = [1.2, 0.8, 3.4, 2.1]
    #
    # argmax returns the index of the largest score
    # within this restricted vector.
    #
    # In this example:
    #   best_index = 3
    #
    # Note that best_index is the position within the legal
    # moves vector, not the original board token.
    #
    # Softmax is unnecessary because it preserves the
    # ordering of logits.

    best_index = argmax(scores[legal_tokens])

    # Return the corresponding legal move to the game engine.
    #
    # The player follows a greedy policy: it selects the
    # highest-scoring legal move without searching future
    # board configurations.

    return moves[best_index]
end


# ============================================================
# 5. Default Transformer player constructor
# ============================================================

# Allow the trained Transformer player to be instantiated
# directly using TransformerPlayer(), without manually
# specifying the checkpoint path.

function TransformerPlayer()

    # Construct the path to the saved Transformer checkpoint.
    #
    # @__DIR__ : Directory containing this source file
    # ".."     : Navigate to the parent directory
    # joinpath : Combine path components
    # normpath : Normalize the resulting file path
    #
    # Expected repository structure:
    #
    #   project/
    #   ├── src/
    #   │   └── transformer_player.jl
    #   └── checkpoints/
    #       └── board_transformer_full_best.jls

    checkpoint_path = normpath(
        joinpath(
            @__DIR__,
            "..",
            "checkpoints",
            "board_transformer_full_best.jls"
        )
    )

    # Verify that the checkpoint exists before loading it.
    # If it does not exist, stop execution with a clear
    # error message.

    isfile(checkpoint_path) ||
        error("Transformer checkpoint not found: $checkpoint_path")

    # Load the trained weights and return the initialized
    # Transformer player.

    return load_transformer_player(checkpoint_path)
end


# ============================================================
# 6. Tournament interface
# ============================================================

# Create a constant alias for TransformerPlayer.
#
# This allows the tournament infrastructure to instantiate
# our trained player using the standardized Player() interface.
#
# Player() is equivalent to TransformerPlayer().
#
# No additional model or copy of the weights is created.

const Player = TransformerPlayer