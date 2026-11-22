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

    board = Reversi.board_to_matrix(game)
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

# Tournament-facing player
const Player = TransformerPlayer
