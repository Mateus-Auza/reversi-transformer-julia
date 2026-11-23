import Reversi
import Serialization

function position_to_token(move)
    return (move.row - 1) * 8 + move.col
end

struct TransformerPlayer{W} <: Reversi.Player
    weights::W
end

function load_transformer_player(path)
    checkpoint = Serialization.deserialize(path)
    return TransformerPlayer(checkpoint.weights)
end

function Reversi.get_move(
    player::TransformerPlayer,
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

    best_index = argmax(scores[legal_tokens])

    return moves[best_index]
end


function TransformerPlayer()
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

# Tournament-facing player
const Player = TransformerPlayer
