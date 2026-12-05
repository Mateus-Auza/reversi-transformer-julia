
using CSV
using DataFrames
using Plots
using Printf

# ============================================================
# 1. Load training history
# ============================================================

history = CSV.read(
    "checkpoints/board_transformer_full_history.csv",
    DataFrame
)

println("Available columns: ", names(history))
println(first(history, 5))

# ============================================================
# 2. Identify columns
# ============================================================

# Adjust these names if your CSV uses different headers.
epochs = history.epoch
train_loss = history.train_loss
val_loss = history.val_loss

# ============================================================
# 3. Identify best validation epoch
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
# 4. Plot training and validation loss
# ============================================================

p = plot(
    epochs,
    train_loss;
    label="Training loss",
    linewidth=2.5,
    marker=:circle,
    markersize=3,
    xlabel="Epoch",
    ylabel="Cross-entropy loss",
    title="Transformer training convergence",
    legend=:topright,
    grid=true,
    size=(900, 550),
    dpi=300
)

plot!(
    p,
    epochs,
    val_loss;
    label="Validation loss",
    linewidth=2.5,
    marker=:square,
    markersize=3
)

vline!(
    p,
    [best_epoch];
    label="Best validation epoch ($best_epoch)",
    linestyle=:dash,
    linewidth=1.5,
    color=:gray
)

# ============================================================
# 5. Save figure
# ============================================================

mkpath("figures")

savefig(p, "figures/transformer_training_loss.png")
savefig(p, "figures/transformer_training_loss.pdf")

display(p)

println("\nFigures saved in figures/")



