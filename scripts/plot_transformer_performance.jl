using CSV
using DataFrames
using Plots
using Printf

# ============================================================
# 1. Configuration
# ============================================================

HISTORY_PATH = "checkpoints/board_transformer_full_history.csv"
EVALUATION_PATH = "outputs/transformer_evaluation.csv"
FIGURE_DIR = "figures"

mkpath(FIGURE_DIR)

# Consistent visual style
TRAIN_COLOR = "#2563EB"
VAL_COLOR = "#EA580C"
POSITIVE_COLOR = "#268577"
NEGATIVE_COLOR = "#C46A5A"

default(
    fontfamily="sans-serif",
    linewidth=2.5,
    markersize=4,
    titlefontsize=14,
    guidefontsize=12,
    tickfontsize=10,
    legendfontsize=10,
    grid=true,
    gridalpha=0.15,
    framestyle=:box,
    background_color=:white,
    foreground_color=:black,
    size=(900, 550),
    dpi=300
)

# ============================================================
# 2. Helper function to save figures
# ============================================================

function save_figure(p, filename)

    savefig(
        p,
        joinpath(FIGURE_DIR, filename * ".png")
    )

    savefig(
        p,
        joinpath(FIGURE_DIR, filename * ".pdf")
    )

    display(p)

    println("Saved: ", filename)
end

# ============================================================
# 3. Load training history
# ============================================================

history = CSV.read(HISTORY_PATH, DataFrame)

sort!(history, :epoch)

println("Available history columns: ", names(history))

epochs = history.epoch
train_loss = history.train_loss
val_loss = history.val_loss

# ============================================================
# 4. Identify best validation epoch
# ============================================================

best_idx = argmin(val_loss)

best_epoch = epochs[best_idx]
best_val_loss = val_loss[best_idx]

@printf(
    "\nBest validation epoch: %d\nBest validation loss: %.5f\n",
    best_epoch,
    best_val_loss
)

# ============================================================
# 5. Training and validation loss
# ============================================================

p_loss = plot(
    epochs,
    train_loss;
    label="Training",
    color=TRAIN_COLOR,
    marker=:circle,
    xlabel="Epoch",
    ylabel="Cross-entropy loss",
    title="Transformer learning curves — Loss",
    legend=:topright
)

plot!(
    p_loss,
    epochs,
    val_loss;
    label="Validation",
    color=VAL_COLOR,
    marker=:square
)

# Highlight best validation epoch
vline!(
    p_loss,
    [best_epoch];
    label="Best validation epoch ($best_epoch)",
    linestyle=:dash,
    linewidth=1.5,
    color=:gray
)

scatter!(
    p_loss,
    [best_epoch],
    [best_val_loss];
    label="",
    color=VAL_COLOR,
    markersize=7,
    markerstrokecolor=:white,
    markerstrokewidth=1.5
)

save_figure(
    p_loss,
    "transformer_training_loss"
)

# ============================================================
# 6. Training and validation accuracy
# ============================================================

if all(
    col -> col in names(history),
    ["train_accuracy", "val_accuracy"]
)

    train_accuracy = history.train_accuracy
    val_accuracy = history.val_accuracy

    # Convert proportions to percentages if necessary.
    if maximum(vcat(train_accuracy, val_accuracy)) <= 1.0

        train_accuracy = 100 .* train_accuracy
        val_accuracy = 100 .* val_accuracy
    end

    p_accuracy = plot(
        epochs,
        train_accuracy;
        label="Training",
        color=TRAIN_COLOR,
        marker=:circle,
        xlabel="Epoch",
        ylabel="Accuracy (%)",
        title="Transformer learning curves — Accuracy",
        legend=:bottomright,
        ylims=(0, 100)
    )

    plot!(
        p_accuracy,
        epochs,
        val_accuracy;
        label="Validation",
        color=VAL_COLOR,
        marker=:square
    )

    # Use the same best epoch selected by validation loss.
    vline!(
        p_accuracy,
        [best_epoch];
        label="Best validation epoch ($best_epoch)",
        linestyle=:dash,
        linewidth=1.5,
        color=:gray
    )

    scatter!(
        p_accuracy,
        [best_epoch],
        [val_accuracy[best_idx]];
        label="",
        color=VAL_COLOR,
        markersize=7,
        markerstrokecolor=:white,
        markerstrokewidth=1.5
    )

    save_figure(
        p_accuracy,
        "transformer_training_accuracy"
    )

    @printf(
        "Validation accuracy at best epoch: %.2f%%\n",
        val_accuracy[best_idx]
    )

else

    @warn """
    Accuracy columns not found.

    Expected columns:
        train_accuracy
        val_accuracy

    Accuracy figure was skipped.
    """
end


# ============================================================
# 7. Load baseline evaluation results
# ============================================================

if isfile(EVALUATION_PATH)

    evaluation = CSV.read(
        EVALUATION_PATH,
        DataFrame
    )

    # Sort opponents by Transformer score rate.
    sort!(evaluation, :score_rate)

    opponents = evaluation.opponent
    scores = Float64.(evaluation.score_rate)

    n_games =
        evaluation.wins .+
        evaluation.draws .+
        evaluation.losses

    opponent_labels = [
        "$(opponents[i]) (n=$(n_games[i]))"
        for i in eachindex(opponents)
    ]

    colors = [
        score >= 50 ? POSITIVE_COLOR : NEGATIVE_COLOR
        for score in scores
    ]

    positions = collect(1:length(opponents))

    # ============================================================
    # 8. Score rate against baseline players
    # ============================================================

    p_score = bar(
        positions,
        scores;
        orientation=:horizontal,
        color=colors,
        linecolor=:transparent,
        bar_width=0.60,
        yticks=(positions, opponent_labels),
        xlabel="Score rate (%)",
        title="Transformer performance against baseline players",
        legend=false,
        size=(1100, 600),
        left_margin=12Plots.mm,
        right_margin=8Plots.mm,
        bottom_margin=5Plots.mm,
        top_margin=5Plots.mm,
        ygrid=false,
        xgrid=true,
        gridalpha=0.15,
        framestyle=:box,
        dpi=300
    )

    # Equal-score reference
    vline!(
        p_score,
        [50];
        color=:gray,
        linestyle=:dash,
        linewidth=1.5,
        label=""
    )

    # Annotate the score rates
    for i in eachindex(scores)

        annotate!(
            p_score,
            scores[i] + 1.5,
            positions[i],
            text(
                @sprintf("%.1f%%", scores[i]),
                10,
                :black,
                :left
            )
        )
    end

    # Explicitly enforce axis limits AFTER adding all elements
    xlims!(p_score, (0, 110))
    ylims!(p_score, (0.5, length(opponents) + 0.5))

    xticks!(p_score, 0:10:100)
    yticks!(p_score, positions, opponent_labels)

    save_figure(
        p_score,
        "transformer_baseline_performance"
    )
end

# ============================================================
# 9. Final message
# ============================================================

println("\n========================================")
println("PERFORMANCE VISUALIZATION COMPLETE")
println("========================================")

println("Figures saved in: ", FIGURE_DIR)