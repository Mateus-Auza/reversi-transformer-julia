
using HomeworkAD
using Reversi
using HTTP
using JSON3

# ============================================================
# 1. Load trained Transformer
# ============================================================

const MODEL_PATH = joinpath(
    @__DIR__, "..", "checkpoints",
    "board_transformer_full_best.jls"
)

const AI = HomeworkAD.load_transformer_player(MODEL_PATH)

const GAME = Ref(Reversi.ReversiGame())
const HUMAN_COLOR = Ref(Int(Reversi.BLACK))
const GAME_LOCK = ReentrantLock()

# ============================================================
# 2. HTTP JSON parsing
# ============================================================

function parse_json_body(req)
    body = req.body

    if body isa HTTP.BytesBody
        return JSON3.read(String(body.data))
    elseif body isa Vector{UInt8}
        return JSON3.read(String(body))
    elseif body isa AbstractString
        return JSON3.read(body)
    else
        error("Unsupported HTTP body type: $(typeof(body))")
    end
end

# ============================================================
# 3. Game logic
# ============================================================

function available_moves()
    return Reversi.valid_moves(GAME[])
end

function is_finished()
    !isempty(available_moves()) && return false

    other = deepcopy(GAME[])
    other.current_player = -other.current_player

    return isempty(Reversi.valid_moves(other))
end

function handle_passes!()
    if !is_finished() && isempty(available_moves())
        println("[GAME] Passing turn")
        GAME[].current_player = -GAME[].current_player
    end
end

function ai_turn!()
    println("[AI] Starting turn")
    flush(stdout)

    handle_passes!()

    if is_finished()
        println("[AI] Game finished")
        return
    end

    println("[AI] Current player: ", GAME[].current_player)
    println("[AI] Human color: ", HUMAN_COLOR[])

    if GAME[].current_player != HUMAN_COLOR[]
        println("[AI] Computing move...")
        flush(stdout)

        move = @time Reversi.get_move(AI, GAME[])

        println("[AI] Selected: ", move)
        flush(stdout)

        if move !== nothing
            success = Reversi.make_move!(GAME[], move)
            println("[AI] Move successful: ", success)
        end
    end

    handle_passes!()

    println("[AI] Turn complete")
    flush(stdout)
end

function state()

    # Absolute encoding for the GUI:
    #  1 = Black
    # -1 = White
    #  0 = Empty
    board = Reversi.board_to_matrix(
        GAME[];
        flip_for_current=false
    )

    legal = if !is_finished() &&
               GAME[].current_player == HUMAN_COLOR[]
        [[m.row, m.col] for m in available_moves()]
        else
            Vector{Int}[]
        end

    black = count(
        x -> x == Reversi.BLACK,
        Iterators.flatten(board)
    )

    white = count(
        x -> x == Reversi.WHITE,
        Iterators.flatten(board)
    )

    # Keep the remaining code of your state() function unchanged.

    finished = is_finished()

    winner = if !finished
        "none"
    elseif black > white
        "black"
    elseif white > black
        "white"
    else
        "draw"
    end

    return (
        board=board,
        legal=legal,
        black=black,
        white=white,
        current=GAME[].current_player,
        human=HUMAN_COLOR[],
        finished=finished,
        winner=winner
    )
end

function new_game!(color)
    println("[GAME] Starting new game: human=$color")

    GAME[] = Reversi.ReversiGame()

    HUMAN_COLOR[] = color == "white" ?
        Int(Reversi.WHITE) : Int(Reversi.BLACK)

    if HUMAN_COLOR[] == Reversi.WHITE
        ai_turn!()
    end

    return state()
end

function human_move!(row, col)
    println("[HUMAN] Clicked ($row, $col)")

    handle_passes!()

    if is_finished()
        println("[GAME] Already finished")
        return state()
    end

    if GAME[].current_player != HUMAN_COLOR[]
        println("[GAME] Not human turn")
        return state()
    end

    moves = available_moves()

    index = findfirst(
        m -> m.row == row && m.col == col,
        moves
    )

    if index === nothing
        println("[GAME] Illegal move")
        return state()
    end

    success = Reversi.make_move!(
        GAME[],
        moves[index]
    )

    println("[HUMAN] Move successful: ", success)

    if success
        ai_turn!()
    end

    return state()
end

# ============================================================
# 4. HTML / CSS / JavaScript
# ============================================================

const HTML = raw"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reversi vs Transformer</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    background: #101820;
    color: #f1f5f9;
    font-family: system-ui, sans-serif;
    display: flex;
    justify-content: center;
    padding: 20px 12px;
}

.container {
    width: min(95vw, 560px);
    margin: 0 auto;
    text-align: center;
}

h1 {
    font-size: 27px;
    margin: 10px 0 5px;
}

.subtitle {
    color: #94a3b8;
    margin-bottom: 18px;
}

.controls {
    display: flex;
    gap: 10px;
    justify-content: center;
    margin-bottom: 16px;
}

button {
    border: none;
    border-radius: 9px;
    padding: 11px 18px;
    cursor: pointer;
    font-weight: 600;
}

.black-btn {
    background: #334155;
    color: white;
}

.white-btn {
    background: #e2e8f0;
    color: #111827;
}

.scoreboard {
    display: flex;
    justify-content: space-around;
    background: #1e293b;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
}

.score {
    font-size: 28px;
    font-weight: 700;
}

.score-label {
    color: #cbd5e1;
    font-size: 13px;
}

.status {
    min-height: 26px;
    margin: 12px 0;
    font-weight: 600;
    color: #a7f3d0;
}

.board-wrap {
    position: relative;
    padding: 20px 6px 6px 20px;
}

.board {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    width: 100%;
    aspect-ratio: 1;
    background: #064e3b;
    border: 5px solid #0b3b2e;
    border-radius: 6px;
    overflow: hidden;
}

.cell {
    min-width: 0;
    min-height: 0;
    background: #16845a;
    border: 1px solid #07583b;
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 0;
}

.cell.legal {
    cursor: pointer;
}

.cell.legal:hover {
    background: #22a06d;
}

.disc {
    width: 79%;
    height: 79%;
    border-radius: 50%;
    box-shadow: 0 2px 5px #0005;
}

.disc.black {
    background: radial-gradient(
        circle at 30% 25%, #555, #090909 70%
    );
}

.disc.white {
    background: radial-gradient(
        circle at 30% 25%, white, #cbd5e1 75%
    );
}

.hint {
    width: 24%;
    height: 24%;
    background: #bbf7d0;
    border-radius: 50%;
    opacity: .65;
}

.coords {
    position: absolute;
    color: #94a3b8;
    font-size: 12px;
}

.top-coords {
    top: 1px;
    left: 20px;
    right: 6px;
    display: grid;
    grid-template-columns: repeat(8, 1fr);
}

.left-coords {
    top: 20px;
    bottom: 6px;
    left: 0;
    display: grid;
    grid-template-rows: repeat(8, 1fr);
    align-items: center;
}

.footer {
    margin-top: 15px;
    font-size: 13px;
    color: #94a3b8;
}
</style>
</head>

<body>
<div class="container">

<h1>Reversi vs Transformer</h1>
<div class="subtitle">Play against your trained Julia Transformer</div>

<div class="controls">
    <button class="black-btn" onclick="newGame('black')">
        Play as Black
    </button>
    <button class="white-btn" onclick="newGame('white')">
        Play as White
    </button>
</div>

<div class="scoreboard">
    <div>
        <div class="score" id="blackScore">2</div>
        <div class="score-label">⚫ Black</div>
    </div>
    <div>
        <div class="score" id="whiteScore">2</div>
        <div class="score-label">⚪ White</div>
    </div>
</div>

<div class="status" id="status">Loading...</div>

<div class="board-wrap">
    <div class="coords top-coords">
        <span>a</span><span>b</span><span>c</span><span>d</span>
        <span>e</span><span>f</span><span>g</span><span>h</span>
    </div>

    <div class="coords left-coords">
        <span>1</span><span>2</span><span>3</span><span>4</span>
        <span>5</span><span>6</span><span>7</span><span>8</span>
    </div>

    <div class="board" id="board"></div>
</div>

<div class="footer">
    Green dots show legal moves.
    Black moves first.
</div>

</div>

<script>
let busy = false;

async function request(path, payload = null) {
    const options = payload === null
        ? {}
        : {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(payload)
        };

    const response = await fetch(path, options);

    if (!response.ok) {
        throw new Error(await response.text());
    }

    return await response.json();
}

function render(data) {
    const board = document.getElementById("board");
    board.innerHTML = "";

    document.getElementById("blackScore").textContent = data.black;
    document.getElementById("whiteScore").textContent = data.white;

    const legal = new Set(
        data.legal.map(move => move.join(","))
    );

    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            const cell = document.createElement("div");
            cell.className = "cell";

            const value = data.board[row][col];
            const key = `${row + 1},${col + 1}`;

            if (value !== 0) {
                const disc = document.createElement("div");
                disc.className = "disc " +
                    (value === 1 ? "black" : "white");
                cell.appendChild(disc);
            } else if (legal.has(key)) {
                cell.classList.add("legal");

                const hint = document.createElement("div");
                hint.className = "hint";
                cell.appendChild(hint);

                cell.onclick = () => playMove(row + 1, col + 1);
            }

            board.appendChild(cell);
        }
    }

    const status = document.getElementById("status");

    if (data.finished) {
        if (data.winner === "draw") {
            status.textContent = "Game over — Draw!";
        } else {
            const humanWon =
                (data.winner === "black" && data.human === 1) ||
                (data.winner === "white" && data.human === -1);

            status.textContent = humanWon
                ? "🎉 You won!"
                : "🤖 Transformer wins!";
        }
    } else {
        status.textContent = "Your turn — select a green dot";
    }
}

async function playMove(row, col) {
    if (busy) return;
    busy = true;

    document.getElementById("status").textContent =
        "Transformer is thinking...";

    try {
        const data = await request("/move", {row, col});
        render(data);
    } catch (error) {
        console.error(error);
        document.getElementById("status").textContent =
            "Error: " + error.message;
    } finally {
        busy = false;
    }
}

async function newGame(color) {
    if (busy) return;
    busy = true;

    try {
        const data = await request("/new", {color});
        render(data);
    } catch (error) {
        console.error(error);
        document.getElementById("status").textContent =
            "Error: " + error.message;
    } finally {
        busy = false;
    }
}

async function init() {
    try {
        render(await request("/state"));
    } catch (error) {
        document.getElementById("status").textContent =
            "Connection error: " + error.message;
    }
}

init();
</script>

</body>
</html>
"""

# ============================================================
# 5. HTTP server
# ============================================================

function json_response(data)
    return HTTP.Response(
        200,
        ["Content-Type" => "application/json"],
        JSON3.write(data)
    )
end

function handle_request(req)
    path = HTTP.URI(req.target).path

    try
        if req.method == "GET" && path == "/"
            return HTTP.Response(
                200,
                ["Content-Type" => "text/html; charset=utf-8"],
                HTML
            )
        end

        if req.method == "GET" && path == "/state"
            return lock(GAME_LOCK) do
                json_response(state())
            end
        end

        if req.method == "POST" && path == "/new"
            data = parse_json_body(req)
            color = String(data.color)

            return lock(GAME_LOCK) do
                json_response(new_game!(color))
            end
        end

        if req.method == "POST" && path == "/move"
            println("[HTTP] Received move request")
            flush(stdout)

            data = parse_json_body(req)

            row = Int(data.row)
            col = Int(data.col)

            println("[HTTP] Human clicked: ($row, $col)")

            return lock(GAME_LOCK) do
                result = human_move!(row, col)
                println("[HTTP] Sending response")
                flush(stdout)
                json_response(result)
            end
        end

        return HTTP.Response(404, "Not found")

    catch err
        println("\n[ERROR] Request failed:")
        showerror(stdout, err, catch_backtrace())
        println()
        flush(stdout)

        return HTTP.Response(
            500,
            ["Content-Type" => "text/plain"],
            sprint(showerror, err)
        )
    end
end

# ============================================================
# 6. Start server
# ============================================================

println()
println("======================================")
println(" REVERSI VS YOUR TRAINED TRANSFORMER")
println("======================================")
println()
println("Open: http://127.0.0.1:8080")
println("Press Ctrl+C to stop.")
println()

HTTP.serve(handle_request, "127.0.0.1", 8080)

