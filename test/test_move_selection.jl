# test_move_selection.jl

using HomeworkAD
using Serialization

matrices = deserialize("models/best_transformer.jls")
weights = Flatten(matrices...)

# Example move history
tokens = [66, 20, 19, 27]

# Example candidate positions
moves = [
    (row=4, col=3),
    (row=5, col=4),
    (row=6, col=5)
]

selected = HomeworkAD.transformer_select_move(
    weights,
    tokens,
    moves
)

println("Selected move: ", selected)

@assert selected in moves

println("Move selection test passed!")



using Reversi

println("Fields of ReversiGame:")
println(fieldnames(Reversi.ReversiGame))

println("\nAvailable methods:")
println(methods(Reversi.get_move))

println("\nReversiGame constructors:")
println(methods(Reversi.ReversiGame))


# We use a move-history Transformer - no board state transformer is needed for this test

using Reversi

game = Reversi.ReversiGame()

println("Initial board:")
println(Reversi.board_to_matrix(game))

println("\nLegal moves:")
moves = Reversi.valid_moves(game)
println(moves)

println("\nMove type:")
println(typeof(first(moves)))

println("\nMove operation:")
println(methods(Reversi.make_move!))

println("\nNext-state operation:")
println(methods(Reversi.next_state))

println("\nCurrent player:")
println(game.current_player)

