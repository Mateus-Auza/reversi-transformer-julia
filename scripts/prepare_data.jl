# Prepare_data.jl
using HomeworkAD
using Reversi
using Random
using Serialization
using Printf

# ============================================================
# 1. Encode Reversi moves
# ============================================================

const PASS_TOKEN = 65
const BOS_TOKEN = 66

function encode_move(move::AbstractString)
    move == "pass" && return PASS_TOKEN

    position = Reversi.string_to_position(move)

    return (position.row - 1) * 8 + position.col
end

function encode_game(record)
    tokens = Int[BOS_TOKEN]

    for move in record.moves
        push!(tokens, encode_move(move))
    end

    return tokens
end

# ============================================================
# 2. Load WTHOR games
# ============================================================

println("Downloading/loading WTHOR games...")

path = download_wthor(2025)
header, games = read_wthor_records(path)

println("Number of games: ", length(games))



function encode_move(move::AbstractString)

    lowercase(move) == "pass" && return PASS_TOKEN

    # Example: "d3"
    @assert length(move) == 2 "Unexpected move: $move"

    col = Int(lowercase(move[1])) - Int('a') + 1
    row = Int(move[2]) - Int('0')

    @assert 1 <= row <= 8 "Invalid row: $move"
    @assert 1 <= col <= 8 "Invalid column: $move"

    return (row - 1) * 8 + col
end


encoded_games = [encode_game(game) for game in games]

# ============================================================
# 3. Validate sequences
# ============================================================

filter!(game -> length(game) >= 2, encoded_games)

@assert all(
    game -> game[1] == BOS_TOKEN,
    encoded_games
)

@assert all(
    game -> all(t -> 1 <= t <= 66, game),
    encoded_games
)

println("Valid encoded games: ", length(encoded_games))

# ============================================================
# 4. Split by game (80% train, 20% validation)
# ============================================================

rng = MersenneTwister(42)

shuffle!(rng, encoded_games)

n_train = floor(Int, 0.8 * length(encoded_games))

train_games = encoded_games[1:n_train]
val_games = encoded_games[n_train+1:end]

@printf(
    "Training games: %d\nValidation games: %d\n",
    length(train_games),
    length(val_games)
)

# ============================================================
# 5. Save prepared data
# ============================================================

mkpath("data/processed")

serialize("data/processed/train_games.jls", train_games)
serialize("data/processed/val_games.jls", val_games)

println("Saved processed datasets.")

println("Example encoded game:")
println(first(encoded_games))


# Checking whether identical games appear in both training and validation

using Serialization

train_games = deserialize("data/processed/train_games.jls")
val_games = deserialize("data/processed/val_games.jls")

train_set = Set(Tuple(g) for g in train_games)
val_set = Set(Tuple(g) for g in val_games)

overlap = intersect(train_set, val_set)

println("Unique training games: ", length(train_set))
println("Unique validation games: ", length(val_set))
println("Identical games in both sets: ", length(overlap))



