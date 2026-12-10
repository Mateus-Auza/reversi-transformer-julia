import Reversi
import Serialization


# 1. Board position to token conversion

# Row-major mapping from board coordinates to tokens (1–64).
function position_to_token(move)
    return (move.row - 1) * 8 + move.col
end


# 2. Transformer player definition

struct Player{W} <: Reversi.Player
    weights::W
end


# 3. Load trained weights

function load_transformer_player(path)

    checkpoint = Serialization.deserialize(path)

    return Player(checkpoint.weights)
end


# 4. Transformer move selection

function Reversi.get_move(
    player::Player,
    game::Reversi.ReversiGame
)

    moves = Reversi.valid_moves(game)

    isempty(moves) && return nothing

    board = Reversi.board_to_matrix(
        game;
        flip_for_current=false
    )

    current_player = game.current_player

    logits = board_transformer(
        board,
        current_player,
        player.weights
    )

    scores = vec(logits)

    legal_tokens = [
        position_to_token(move)
        for move in moves
    ]

    # Select the highest-scoring legal move.
    # Softmax is unnecessary because it preserves logit ordering.
    best_index = argmax(scores[legal_tokens])

    return moves[best_index]
end


# 5. Default constructor for the tournament interface

function Player()

    checkpoint_path = normpath(
        joinpath(
            @__DIR__,
            "..",
            "checkpoints",
            "board_transformer_full_best.jls"
        )
    )

    isfile(checkpoint_path) ||
        error("Transformer checkpoint not found: $checkpoint_path")

    return load_transformer_player(checkpoint_path)
end