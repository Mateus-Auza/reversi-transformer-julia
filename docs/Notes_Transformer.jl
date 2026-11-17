# Notes - Transformers

# Transformer architecture:
# Decoder-only Transformer that predicts the next move from previous moves - as seen in the course
# See your branches "git branch -r"
"""
-> origin is the name of your remote GitLab repository.

  origin/Branch_Jovan
  origin/Branch_Mateus
  origin/Branch_Mateus_2.0
  origin/HEAD -> origin/main    # symbolic reference indicating the default branch of that remote, currently origin/main.
  origin/main                   # is your local reference to the main branch on GitLab, updated when you fetch.
"""

"""
1. Token embedding + positional embedding
2. 2 layers of transformer blocks, each consisting of:
    - Multi-head self-attention
    - Feed-forward network
    - Layer normalization and residual connections

3. Output layer: Linear output layer

4. Select highest-scoring legal move

"""

#using Pkg
#Pkg.activate(".")
#using HomeworkAD

# Output for ChatGPT:
"""
#=============================================
Stage 1 — Project overview and architecture
#=============================================

#------------------------------
1. Project structure
#------------------------------
On powershell, run:

>> tree /F /A

Copy the output into the conversation.

#------------------------------
2. Project description
#------------------------------

Send README.md (official instructions) and Project.toml 

#=========================================
Stage 2 — Understand the implementation
#=========================================

Send the source files in the following order.

# update_project_review.ps1
# Run from anywhere; paths are relative to the project root.

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$review = Join-Path $root "project_review"

New-Item -ItemType Directory -Force -Path $review | Out-Null

Push-Location $root

try {
    # 1. Generate project context
    $files = @(
        "README.md",
        "Project.toml",
        "src/HomeworkAD.jl",
        "src/flatten.jl",
        "src/forward.jl",
        "src/reverse_vectorized.jl",
        "src/reversi.jl",
        "src/wthor.jl",
        "src/board_transformer.jl",
        "scripts/prepare_reversi_data.jl",
        "scripts/train_transformer.jl",
        "scripts/evaluate_transformer.jl",
        "scripts/benchmark_ad_scaling.jl",
        "scripts/benchmark_training_gradients.jl",
        "scripts/overfit_small_dataset.jl",
        "test/runtests.jl",
        "test/test_transformer_gradients.jl",
        "test/test_move_selection.jl",
        "test/test_checkpoint.jl"
    )

    $context = Join-Path $review "project_context.txt"

    "PROJECT STRUCTURE`r`n" |
        Set-Content $context -Encoding utf8

    tree /F /A |
        Out-File $context -Append -Encoding utf8

    foreach ($file in $files) {
        if (Test-Path $file) {
            "`r`n==================================================" |
                Add-Content $context
            "FILE: $file" | Add-Content $context
            "==================================================" | Add-Content $context

            Get-Content $file | Add-Content $context
        }
        else {
            Write-Warning "Missing file: $file"
        }
    }

    # 2. Copy existing training history
    $history = "checkpoints/board_transformer_full_history.csv"

    if (Test-Path $history) {
        Copy-Item $history (
            Join-Path $review "training_results.csv"
        ) -Force
    }
    else {
        Write-Warning "Training history not found."
    }

    # 3. Record Git state
    $gitInfo = Join-Path $review "git_status.txt"

    @(
        "=== CURRENT BRANCH ==="
        (git branch --show-current)
        ""
        "=== STATUS ==="
        (git status)
        ""
        "=== RECENT COMMITS ==="
        (git log --oneline -5)
    ) | Set-Content $gitInfo -Encoding utf8

    # 4. Run tests
    Write-Host "Running Julia tests..."

    $testOutput = Join-Path $review "test_results.txt"

    & julia --project=. -e "using Pkg; Pkg.test()" *>&1 |
        Out-File $testOutput -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Julia tests failed. Check test_results.txt."
    }

    # 5. Run benchmarks
    Write-Host "Running benchmarks..."

    $benchmarkOutput = Join-Path $review "benchmark_results.txt"

    "=== AD SCALING BENCHMARK ===" |
        Set-Content $benchmarkOutput -Encoding utf8

    & julia --project=. scripts/benchmark_ad_scaling.jl *>&1 |
        Out-File $benchmarkOutput -Append -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "AD scaling benchmark failed."
    }

    "=== TRANSFORMER GRADIENT BENCHMARK ===" |
        Add-Content $benchmarkOutput

    & julia --project=. scripts/benchmark_training_gradients.jl *>&1 |
        Out-File $benchmarkOutput -Append -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Transformer gradient benchmark failed."
    }

    # 6. Create updated ZIP
    $zip = Join-Path $root "LINMA2472_project_review.zip"

    Compress-Archive -Path $review -DestinationPath $zip -Force

    Write-Host ""
    Write-Host "Project review updated successfully."
    Write-Host "Folder: $review"
    Write-Host "ZIP: $zip"
}
finally {
    Pop-Location
}


"""











"""
Order:
run test_more_layers
include("src/reverse_vectorized.jl")
include("src/transformer.jl")
include("scripts/test_board_gradient.jl")
include("scripts/prepare_board_data.jl")
include("scripts/train_board_transformer.jl")
"""

"""
# Project Handover — HomeworkAD Reversi Transformer (November 2026)

## 1. Project objective

I am working on a Julia project for the UCLouvain course **Algorithms in Data Science**, using the `HomeworkAD` package.

The objective is to implement and train a **Transformer that predicts Reversi (Othello) moves**, using WTHOR game records and a custom vectorized reverse-mode automatic differentiation engine.

The implementation uses Julia and `HomeworkAD`, without relying on external automatic differentiation frameworks such as Flux/Zygote.

The project currently uses a **board-state Transformer**, rather than a move-history Transformer.

**Current status:** The Transformer architecture, dataset preparation, gradient checks, overfitting experiment, benchmarks, and pilot training are working. Full-dataset training is the current/next step.

---

## 2. Project architecture and files

### Core source files

**`src/reverse_vectorized.jl`**

Implements custom reverse-mode automatic differentiation for vectorized operations.

This is an essential component because the Transformer relies on it to compute gradients.

We have not yet performed a complete final review of this file. However, the gradient checks and training experiments provide strong evidence that the operations used by the Transformer work.

Do not modify it unnecessarily without identifying a specific issue.

**`src/transformer.jl`**

Implements a board-state Transformer for Reversi.

Architecture:

- 64 tokens, one per board square.
- Four input features per square: empty, black, white, and current player.
- Fixed sinusoidal positional encoding.
- Single-head bidirectional self-attention.
- One Transformer block.
- Residual connections.
- Feed-forward network with `tanh` activation.
- One output logit per board square.
- Legal-move masking.
- Masked cross-entropy loss.

The model has seven parameter matrices, stored in a `Flatten` object:

| Parameter | Dimensions |
|---|---|
| `W_embed` | 4 × d |
| `W_Q` | d × d |
| `W_K` | d × d |
| `W_V` | d × d |
| `W1` | d × d_ff |
| `W2` | d_ff × d |
| `W_out` | d × 1 |

Current experimental architecture: `d = 16`, `d_ff = 32`.

Important functions include:

- `board_features`
- `embed_board`
- `board_attention`
- `board_transformer_block`
- `board_transformer`
- `legal_move_mask`
- `board_state_loss`
- `board_select_move`

The loss uses a detached numerical maximum for log-sum-exp stabilization:

```julia
max_logit = maximum(_node_value(masked_logits))
```

This avoids requiring a differentiable `maximum` operation in the custom AD engine.

### Scripts

**`scripts/prepare_board_data.jl`**

Downloads and processes WTHOR games from 2025.

- 2,821 games.
- Training split: 2,256 games.
- Validation split: 565 games.
- Splitting occurs at the game level to avoid placing positions from the same game in both sets.
- Game moves are replayed to generate board-state examples.
- Pass moves are replayed but excluded as prediction targets.
- Target moves and legal moves are encoded as row-major tokens from 1 to 64.

Generated files:

```text
data/processed/train_board.jls
data/processed/val_board.jls
```

Dataset sizes:

- Training: 135,120 positions.
- Validation: 33,850 positions.

Each example contains:

```julia
(
    board = ...,
    current_player = ...,
    target = ...,
    legal_tokens = ...
)
```

Data preparation is complete. It does not need to be repeated unless the dataset or preprocessing changes.

**`scripts/test_board_gradient.jl`**

Tests the custom AD gradients against central finite differences.

All seven parameter matrices passed the tested checks.

The test used an opening Reversi position with legal moves and a valid target.

This establishes correctness for the tested gradient entries, not every possible operation or board state.

**`scripts/overfit_board.jl`**

Tests whether the Transformer can memorize eight distinct board positions.

Uses:

- Adam optimizer.
- Learning rate 0.001.
- Batch size 8.
- 400 epochs.
- `d = 16`, `d_ff = 32`.

Results:

| Metric | Initial | Final |
|---|---:|---:|
| Cross-entropy loss | 1.6334 | 0.0004 |
| Training accuracy | 37.5% | 100% |

100% accuracy was first achieved at epoch 220.

An important bug was corrected: accuracy must be calculated using **only legal moves**, rather than taking `argmax` across all 64 unmasked logits.

This experiment passed and does not need to be repeated unless the model or AD engine changes.

**`scripts/benchmark_board.jl`**

Benchmarks custom AD gradient computation.

Initial benchmark:

- 100 gradients.
- Mean 5.8 ms.
- Median 0.4 ms.

Improved benchmark after warm-up:

- 1,000 gradients.
- Total time: 1.497 seconds.
- Average: 0.001497 seconds per gradient.
- Throughput: approximately 668 gradients per second.
- Estimated full-dataset gradient time: 3.37 minutes per epoch.

The actual pilot training ran faster than this estimate, so benchmark timing should be treated as approximate.

**`scripts/train_board_transformer.jl`**

Implements Adam training and evaluation.

The original pilot version supports:

- Training and validation subsets.
- Masked cross-entropy loss.
- Legal-move prediction accuracy.
- Random-legal-move baseline.
- Adam optimizer.
- Best-model checkpointing.

A newer full-training version was proposed, with:

- Full training and validation datasets.
- 20 epochs.
- Batch size 8.
- Learning rate 0.001.
- Early stopping with patience 5.
- Resumable checkpoints including Adam state and RNG state.
- Best-model checkpoints.
- CSV training history.

The full-training version has been provided but its execution has **not yet been confirmed**.

---

## 3. Training experiments and results

### Experiment A — Eight-position overfitting

Result: 100% training accuracy, loss 0.0004.

Conclusion: The Transformer can learn from gradients produced by the custom AD engine.

### Experiment B — Small pilot

Configuration:

- 2,000 training positions.
- 500 validation positions.
- 10 epochs.
- Adam, learning rate 0.001.
- Batch size 8.

Results:

| Metric | Initial | Epoch 10 |
|---|---:|---:|
| Training loss | 1.9168 | 1.8389 |
| Validation loss | 1.9344 | 1.8888 |
| Training accuracy | 23.30% | 27.20% |
| Validation accuracy | 21.00% | 28.60% |

Random legal-move baseline: 18.33%.

Conclusion: The model learns some patterns that generalize beyond the training examples.

### Experiment C — Larger pilot

Configuration:

- 20,000 training positions.
- 5,000 validation positions.
- 20 planned epochs.
- Adam, learning rate 0.001.
- Batch size 8.

Training was interrupted after epoch 13.

Selected results:

| Epoch | Training loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| 0 | 1.9239 | 1.9183 | 21.28% |
| 3 | 1.8210 | 1.8194 | 27.84% |
| 5 | 1.7766 | 1.7820 | 31.10% |
| 8 | 1.7411 | 1.7448 | 32.94% |
| 11 | 1.7194 | 1.7247 | 33.50% |
| 12 | 1.7147 | 1.7249 | 34.20% |
| 13 | 1.7234 | 1.7276 | 33.12% |

Random legal-move baseline: 19.23%.

Best validation loss: 1.7247 at epoch 11.

Highest observed validation accuracy: 34.20% at epoch 12.

Training time: approximately 16–23 seconds per epoch.

The interruption was caused by `Ctrl+C`, not a confirmed model or AD error.

A best-model checkpoint was saved at epoch 11, assuming the file was not subsequently overwritten.

Conclusion: More data improves validation performance. There is no clear evidence of severe overfitting at this stage.

---

## 4. Full training plan

Proposed configuration:

```julia
d = 16
d_ff = 32

learning_rate = 0.001
epochs = 20
batch_size = 8
patience = 5

n_train = 135120
n_val = 33850
```

Estimated runtime: approximately 45–75 minutes, subject to actual performance.

Proposed checkpoint files:

```text
checkpoints/board_transformer_full_best.jls
checkpoints/board_transformer_full_resume.jls
checkpoints/board_transformer_full_history.csv
```

The full-training script is intended to save the best model and resumable optimizer state after every completed epoch.

If training is interrupted, rerunning the script should resume from the last completed epoch.

If training finishes, the saved best-model weights can be loaded for inference without retraining.

---

## 5. What has been established?

Completed:

- WTHOR download and parsing.
- Board-state dataset preparation.
- Single-block Transformer implementation.
- Custom AD gradient checks for seven parameter matrices.
- Successful eight-position overfitting.
- Sustained gradient benchmarking.
- Small and medium pilot training.
- Evidence of improving held-out move-prediction accuracy.

Not yet completed or verified:

- Full review of `reverse_vectorized.jl`.
- Confirmed successful full-dataset training.
- Final held-out test evaluation.
- Evaluation of Reversi playing strength.
- Comparison against stronger baselines.
- Final code cleanup and project documentation.

The current validation metric is **expert-move prediction accuracy**, not game-winning probability.

---

## 6. Recommended next steps

1. Review `src/reverse_vectorized.jl` and its tests to verify the custom AD implementation satisfies the assignment requirements.
2. Review `src/transformer.jl` and confirm the AD rules support every operation used.
3. Run the full-dataset training script with resumable checkpointing.
4. Analyze training and validation learning curves.
5. Create `scripts/evaluate_board_transformer.jl` to load the best checkpoint and evaluate on a separate held-out test set.
6. Test the trained model in Reversi gameplay against a random legal-move player and, if feasible, a simple heuristic baseline.
7. Prepare final project documentation explaining the architecture, AD implementation, experiments, and limitations.

Do not modify the AD engine or architecture without a specific reason while full training is running.

---

## 7. Important Julia workflow

The project is run from its root directory in VS Code.

Inside the Julia REPL:

```julia
using HomeworkAD
include("scripts/train_board_transformer.jl")
```

In PowerShell, instead:

```powershell
julia --project=. scripts/train_board_transformer.jl
```

Do not type the `julia --project=.` shell command inside the Julia REPL.

The source file `src/transformer.jl` should normally be loaded through the `HomeworkAD` module rather than separately included into `Main`.

When returning to the project, first check whether full training finished and whether the best-model checkpoint exists.

---

## 8. What I want from ChatGPT next

Help me complete the project systematically without unnecessary changes.

Priorities:

- Verify the custom vectorized reverse-mode AD implementation.
- Confirm that the full training and checkpointing code is correct.
- Evaluate the trained Transformer rigorously.
- Identify whether architecture improvements are justified by the results.
- Ensure the final implementation satisfies the UCLouvain HomeworkAD assignment requirements.

Please distinguish between code that has already been tested successfully and code that has merely been proposed. Avoid rewriting working components unless a correctness issue or clear improvement justifies it.
"""

