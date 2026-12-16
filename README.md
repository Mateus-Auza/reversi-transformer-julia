# Vectorized AD and a Transformer-Based Reversi Agent

![Julia](https://img.shields.io/badge/Julia-1.11+-9558B2?logo=julia&logoColor=white)
![Course](https://img.shields.io/badge/UCLouvain-LINMA2472-003B73)
![License](https://img.shields.io/badge/License-MIT-green)

**LINMA2472 — Algorithms in Data Science | UCLouvain | 2026**

An end-to-end implementation of vectorized reverse-mode automatic differentiation (AD) and a transformer-based Reversi agent in Julia.

The project explores how automatic differentiation can efficiently train a neural network using a custom differentiation engine. A lightweight spatial transformer learns to predict moves from historical Reversi games and competes against several classical game-playing algorithms.

## Key results

| Metric | Result |
| --- | ---: |
| Trainable parameters | **1,872** |
| Training epochs | 20 |
| Best validation accuracy | **37.40%** |
| Best validation cross-entropy | **1.6554** |
| Gradient-to-forward runtime ratio | **≈ 3×** |
| Win rate against Random | 86% |
| Win rate against Greedy | 71% |
| Win rate against Mobility | 78% |

## Table of contents

- [Project architecture](#project-architecture)
- [Quick start](#quick-start)
- [1. Reversi and data preparation](#1-reversi-and-data-preparation)
- [2. Transformer architecture](#2-transformer-architecture)
- [3. Training](#3-training)
- [4. Vectorized reverse-mode automatic differentiation](#4-vectorized-reverse-mode-automatic-differentiation)
- [5. Transformer-based Reversi agent](#5-transformer-based-reversi-agent)
- [6. Competitive evaluation](#6-competitive-evaluation)
- [7. Conclusions and future work](#7-conclusions-and-future-work)
- [8. Reproducing the experiments](#8-reproducing-the-experiments)
- [Repository structure](#repository-structure)
- [References](#references)

## Project architecture

The project connects historical game reconstruction, supervised learning, automatic differentiation and competitive evaluation.

```mermaid
flowchart TD
    A[WTHOR 2025 Dataset] --> B[Game Reconstruction]
    B --> C[Board Representation]
    C --> D[Spatial Transformer]
    D --> E[Masked Cross-Entropy Loss]
    E --> F[Vectorized Reverse-Mode AD]
    F --> G[Adam Optimizer]
    G -->|Parameter updates| D
    D --> H[Best Validation Checkpoint]
    H --> I[Transformer Player]
    I --> J[Evaluation Against Baselines]

    style D fill:#2563eb,color:#fff
    style F fill:#7c3aed,color:#fff
    style I fill:#059669,color:#fff
```

## Quick start

### Prerequisites

- Julia 1.11 or later
- Git

The repository includes processed datasets and pretrained transformer
weights. No additional data downloads or model training are required
to play against or evaluate the trained agent.

### 1. Clone the repository

```bash
git clone https://github.com/Mateus-Auza/LINMA2472-HomeworkAD.git
cd LINMA2472-HomeworkAD
```

### 2. Install dependencies

From the repository root, instantiate the Julia project environment.

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

The first installation may take several minutes due to dependency
installation and precompilation.

### 3. Verify the installation

```bash
julia --project=. -e "using HomeworkAD; import Reversi"
```

If the command completes without errors, the project packages
are available.

### 4. Play against the Transformer

Start Julia with the project environment.

```bash
julia --project=.
```

Run the following commands inside the Julia REPL.

```julia
using HomeworkAD
import Reversi

Reversi.play_game(
    Reversi.HumanPlayer(),
    HomeworkAD.Player()
)
```

The agent automatically loads the pretrained weights from
`checkpoints/board_transformer_full_best.jls`.

### 5. Evaluate the trained agent

From the repository root, run the following command in your terminal.

```bash
julia --project=. scripts/evaluate_transformer.jl
```

The evaluation benchmarks the pretrained Transformer against
several classical Reversi agents, prints a performance summary
and saves the results to `outputs/transformer_evaluation.csv`.

---

## 1. Reversi and data preparation

### Dataset

The transformer is trained using historical Reversi games from the **2025 WTHOR database**.

Each recorded game contains a sequence of moves. Replaying these games allows us to reconstruct intermediate board positions and generate supervised learning examples.

The dataset is split at the game level before generating training examples. This prevents positions from the same game from appearing in both subsets.

| Subset | Proportion |
| --- | ---: |
| Training | 80% |
| Validation | 20% |

### Game reconstruction

For each recorded game, we:

1. Initialize the standard Reversi board.
2. Compute the legal moves for the current player.
3. Handle forced passes.
4. Verify that the recorded move is legal.
5. Store the current board and target move.
6. Apply the move and continue replaying the game.

Each training example contains four elements.

| Element | Description |
| --- | --- |
| Board | Current 8 × 8 board configuration |
| Player | Side to move |
| Legal moves | Available actions |
| Target | Move played in the historical game |

### Data preparation pipeline

```mermaid
flowchart LR
    A[Historical Games] --> B[Game-Level Split]
    B --> C[Training Games]
    B --> D[Validation Games]
    C --> E[Replay Games]
    D --> F[Replay Games]
    E --> G[Training Examples]
    F --> H[Validation Examples]
```

**Implementation:** [prepare_reversi_data.jl](scripts/prepare_reversi_data.jl)

---

## 2. Transformer architecture

We implement a lightweight spatial transformer that processes the entire Reversi board simultaneously.

Each square corresponds to a token. Bidirectional self-attention allows the model to capture relationships between distant squares.

### Model configuration

| Hyperparameter | Value |
| --- | --- |
| Board dimensions | 8 × 8 |
| Sequence length | 64 |
| Input features | 4 |
| Embedding dimension | 16 |
| Attention heads | 1 |
| Transformer layers | 1 |
| Feed-forward dimension | 32 |
| Activation function | tanh |
| Positional encoding | Sinusoidal |
| Attention mechanism | Bidirectional |
| Residual connections | Yes |
| Layer normalization | No |
| **Trainable parameters** | **1,872** |

### Board representation

Each of the 64 board squares is represented by four features.

- Empty square
- Black disc
- White disc
- Current player

The resulting input matrix is

$$
X \in \mathbb{R}^{64 \times 4}
$$

A learned linear projection maps each token into a 16-dimensional embedding space. Sinusoidal positional encodings provide information about the location of each square.

### Architecture

```mermaid
flowchart TD
    A["Board representation (64 × 4)"]
    B["Linear projection (64 × 16)"]
    C[Sinusoidal positional encoding]
    D[Single-head self-attention]
    E[Residual addition]
    F[Feed-forward network]
    G[Residual addition]
    H[Output projection]
    I[64 move logits]

    A --> B --> C --> D --> E --> F --> G --> H --> I
    C --> E
    E --> G

    style D fill:#2563eb,color:#fff
    style F fill:#7c3aed,color:#fff
    style I fill:#059669,color:#fff
```

### Self-attention

The model computes scaled dot-product attention over all board positions.

$$
\mathrm{Attention}(Q,K,V) =
\mathrm{softmax}\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

The query, key and value matrices are obtained through learned linear projections of the embedded input $H$.

$$
Q = HW_Q, \qquad K = HW_K, \qquad V = HW_V
$$

All squares can attend to one another because the entire board is observable.

### Feed-forward network

The feed-forward network applies two linear transformations with a nonlinear activation.

$$
\mathrm{Attention}(Q,K,V) =
\mathrm{softmax}\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

Residual connections are applied around both the attention mechanism and the feed-forward network.

### Parameter count

| Component | Dimensions | Parameters |
| --- | --- | ---: |
| Input projection | 4 × 16 | 64 |
| Query, key and value | 3 × 16 × 16 | 768 |
| Feed-forward network | 2 × 16 × 32 | 1,024 |
| Output projection | 16 × 1 | 16 |
| **Total** | | **1,872** |

### Loss function

The transformer produces one logit per board square. Illegal moves are excluded from the probability distribution using masked cross-entropy.

$$
\mathcal{L}(\theta) = -\log\left(\frac{\exp(z_y)}{\sum_{j\in\mathcal{A}(s)}\exp(z_j)}\right)
$$

Where:

- $z_j$ is the predicted logit for square $j$.
- $\mathcal{A}(s)$ is the set of legal moves in state $s$.
- $y$ is the recorded target move.

This ensures that the model learns to distinguish between legal alternatives.

**Implementation:** [board_transformer.jl](src/board_transformer.jl)

---

## 3. Training

The transformer is trained through supervised learning using our custom reverse-mode AD engine and the Adam optimizer.

### Training configuration

| Hyperparameter | Value |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 8 |
| Epochs | 20 |
| Loss function | Masked cross-entropy |
| Model selection | Minimum validation loss |

### Training procedure

At each epoch, the training examples are shuffled and processed in mini-batches.

The gradient of the mini-batch loss is computed by averaging the individual gradients.

$$
g_B =\frac{1}{|B|} \sum_{i \in B} \nabla_\theta \mathcal{L}_i(\theta)
$$

The Adam optimizer uses these gradients to update the model parameters.

Training and validation metrics are recorded after every epoch. The checkpoint with the lowest validation loss is retained for evaluation.

### Training results

#### Cross-entropy loss

![Training and validation loss](figures/transformer_training_loss.png)

#### Move prediction accuracy

![Training and validation accuracy](figures/transformer_training_accuracy.png)

| Epoch | Validation loss | Validation accuracy |
| --- | ---: | ---: |
| 1 | 1.7513 | 32.79% |
| 18 | 1.6572 | **37.40%** |
| **19** | **1.6554** | 36.84% |
| 20 | 1.6576 | 36.83% |

The training results highlight three observations.

- **Learning:** Validation cross-entropy decreases over training.
- **Generalization:** Training and validation losses remain close throughout the final epochs.
- **Checkpoint selection:** Epoch 19 achieves the lowest validation loss and is selected for competitive evaluation.

The highest prediction accuracy occurs at epoch 18. Cross-entropy additionally accounts for the probability assigned to the recorded move, which explains why the two metrics can reach their optimum at different epochs.

> [!NOTE]
> The selected model achieves a training loss of 1.6534 and a validation loss of 1.6554 at epoch 19.

**Related files**

- [Training script](scripts/train_transformer.jl)
- [Training history](checkpoints/board_transformer_full_history.csv)
- [Best checkpoint](checkpoints/board_transformer_full_best.jls)

---

## 4. Vectorized reverse-mode automatic differentiation

A central objective of this project is to implement an efficient reverse-mode automatic differentiation engine capable of differentiating the transformer.

### Computational graph

The differentiation engine represents mathematical computations as a directed acyclic graph (DAG).

Each node stores four components.

| Field | Description |
| --- | --- |
| `op` | Mathematical operation |
| `args` | Input nodes |
| `value` | Result of the forward computation |
| `metadata` | Information required for differentiation |

The vectorized implementation allows entire matrix operations to be represented by individual computational graph nodes.

### Scalar vs. vectorized AD

| Property | Scalar AD | Vectorized AD |
| --- | --- | --- |
| Operation granularity | Individual scalars | Arrays and matrices |
| Computational graph | Larger | More compact |
| Graph traversal overhead | Higher | Lower |
| Differentiation rules | Scalar operations | Array operations |

For example, a matrix multiplication can be represented as a single operation in the vectorized graph, even when the dimensions of the matrices increase.

### Reverse-mode differentiation

The gradient computation consists of four main stages.

1. Initialize the input nodes.
2. Evaluate the function and construct the computational graph.
3. Traverse the graph in reverse topological order.
4. Extract the accumulated parameter gradients.

```mermaid
flowchart TD
    A[Initialize parameter nodes]
    B[Forward evaluation]
    C[Construct computational graph]
    D[Backward traversal]
    E[Accumulate derivatives]
    F[Extract parameter gradients]

    A --> B --> C --> D --> E --> F

    style B fill:#2563eb,color:#fff
    style D fill:#7c3aed,color:#fff
    style F fill:#059669,color:#fff
```

During the forward evaluation, the engine records the operations required to compute the scalar loss.

The backward pass initializes the output derivative to one and traverses the graph in reverse topological order.

### Pullbacks

Each differentiable operation defines a pullback that propagates derivative information from its output to its inputs.

For a general differentiable function

$$
y=f(x)
$$

the reverse-mode update follows the vector-Jacobian product

$$
\bar{x} \mathrel{+}= J_f(x)^\top \bar{y}
$$

This allows the engine to compute gradients without explicitly constructing the full Jacobian.

When a parameter contributes to several computational paths, the corresponding gradient contributions are accumulated.

**Implementation:** [reverse_vectorized.jl](src/reverse_vectorized.jl)

### Performance benchmarks

We benchmark the cost of gradient computation against a forward loss evaluation for different transformer dimensions.

| Embedding dimension | Feed-forward dimension |
| ---: | ---: |
| 8 | 16 |
| 16 | 32 |
| 32 | 64 |

Across the tested configurations, gradient computation costs approximately three times a forward evaluation.

$$
\frac{T_{\mathrm{gradient}}}
{T_{\mathrm{forward}}}
\approx 3
$$

The main observations are:

- Gradient computation remains within a small constant factor of forward evaluation.
- The number of allocations remains approximately constant across the tested dimensions.
- Increasing model dimensions increases the computational cost of matrix operations.

These observations are consistent with the **Cheap Gradient Theorem**, which establishes a constant-factor bound on the arithmetic complexity of reverse-mode differentiation under standard assumptions.

Matrix multiplication remains a potential computational bottleneck as model dimensions increase.

> [!NOTE]
> Execution times depend on hardware, memory allocation and runtime conditions.

**Benchmark:** [benchmark_ad_scaling.jl](scripts/benchmark_ad_scaling.jl)

---

## 5. Transformer-based Reversi agent

The trained transformer is integrated into the Reversi game environment through `HomeworkAD.Player()`.

The player loads the best validation checkpoint and selects moves using a single forward evaluation.

### Decision-making

For each game position, the agent:

1. Retrieves the current board and player.
2. Computes the available legal moves.
3. Passes if no legal move exists.
4. Evaluates the transformer.
5. Selects the legal move with the highest predicted logit.

The resulting policy is

$$
\pi_\theta(s) = \underset{a\in\mathcal{A}(s)}{\arg\max} \;z_\theta(s)_a
$$

Applying softmax is unnecessary during inference because it preserves the ordering of the logits.

The agent makes decisions directly from the learned model without performing explicit game-tree search.

### Inference pipeline

```mermaid
flowchart TD
    A[Current game state] --> B[Compute legal moves]
    B --> C{Legal moves available?}
    C -->|No| D[Pass]
    C -->|Yes| E[Encode board]
    E --> F[Transformer forward pass]
    F --> G[Restrict logits to legal moves]
    G --> H[Select highest-scoring move]

    style F fill:#2563eb,color:#fff
    style H fill:#059669,color:#fff
```

**Implementation:** [reversi.jl](src/reversi.jl)

---

## 6. Competitive evaluation

### Evaluation protocol

The transformer is evaluated against seven baseline agents using randomized opening sequences.

To reduce the influence of opening positions and starting colors, each opening is played twice with the players switching colors.

| Setting | Value |
| --- | --- |
| Random seed | 42 |
| Random opening length | 8 moves |
| Games per standard opponent | 100 |
| Games against Minimax and MCTS | 20 each |
| Color assignment | Both Black and White |

The score accounts for wins and draws.

$$
\mathrm{Score}=\frac{W+0.5D}{W+D+L} \times 100
$$

Where $W$, $D$ and $L$ represent wins, draws and losses, respectively.

### Results

![Transformer performance against baselines](figures/transformer_baseline_performance.png)

| Opponent | Wins | Draws | Losses | Win rate | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 86 | 5 | 9 | 86% | **88.5%** |
| Mobility | 78 | 2 | 20 | 78% | **79.0%** |
| Greedy | 71 | 3 | 26 | 71% | **72.5%** |
| Minimax (depth 3) | 13 | 0 | 7 | 65% | **65.0%** |
| MCTS (100 iterations) | 6 | 1 | 13 | 30% | 32.5% |
| Corner | 27 | 2 | 71 | 27% | 28.0% |
| Heuristic | 27 | 2 | 71 | 27% | 28.0% |

### Discussion

Despite having only 1,872 trainable parameters, the transformer performs competitively against several baseline strategies.

It achieves particularly strong results against Random, Mobility and Greedy. Its lower performance against Corner and Heuristic suggests that some strategic patterns remain difficult for the model to capture.

The results against Minimax and MCTS should be interpreted cautiously because each evaluation contains only 20 games. A single additional win instead of a loss changes the score by five percentage points.

Prediction accuracy and competitive performance measure different capabilities. Several moves may be strategically sound in a given position, while supervised prediction accuracy rewards only the move recorded in the historical game.

**Implementation:** [evaluate_transformer.jl](scripts/evaluate_transformer.jl)

---

## 7. Conclusions and future work

### Conclusions

This project demonstrates an end-to-end machine learning pipeline built around a custom automatic differentiation engine.

The main achievements are:

- **Efficient differentiation.** Gradient computation requires approximately three times the runtime of forward evaluation across the tested model sizes.
- **Compact architecture.** A transformer containing only 1,872 parameters learns meaningful move preferences from historical games.
- **Competitive performance.** The trained agent achieves winning records against several classical baseline strategies.
- **End-to-end integration.** The same differentiation engine supports transformer training and produces a playable Reversi agent.

### Limitations and future work

| Current limitation | Potential improvement |
| --- | --- |
| Single transformer layer | Deeper architectures |
| Single attention head | Multi-head attention |
| No layer normalization | Introduce layer normalization |
| Limited model capacity | Larger embedding dimensions |
| Supervised imitation learning | Reinforcement learning through self-play |
| Direct move prediction | Combining learned policies with tree search |
| Limited evaluation samples | More games and multiple random seeds |

Future experiments could investigate how each architectural modification affects prediction accuracy, computational efficiency and competitive playing strength.

---

## 8. Reproducing the experiments

### Prepare the dataset

```bash
julia --project=. scripts/prepare_reversi_data.jl
```

### Train the transformer

```bash
julia --project=. scripts/train_transformer.jl
```

### Benchmark automatic differentiation

```bash
julia --project=. scripts/benchmark_ad_scaling.jl
```

### Evaluate the transformer

```bash
julia --project=. scripts/evaluate_transformer.jl
```

### Run the tests

```bash
julia --project=. -e "using Pkg; Pkg.test()"
```

The test suite covers first-order differentiation, attention, transformer gradients, game reconstruction, checkpoints and move selection. Second-order tests are disabled by default.

> [!IMPORTANT]
> Training automatically resumes when `checkpoints/board_transformer_full_resume.jls` exists. To start a fresh training run, back up the existing checkpoints and training history, then move the resume checkpoint outside the directory. Running data preparation overwrites the processed datasets.

---

## Repository structure

```text
.
├── src/
│   ├── reverse_vectorized.jl          # Vectorized reverse-mode AD
│   ├── board_transformer.jl           # Transformer architecture
│   └── reversi.jl                     # Reversi agent
├── scripts/
│   ├── prepare_reversi_data.jl        # Dataset preparation
│   ├── train_transformer.jl           # Training procedure
│   ├── benchmark_ad_scaling.jl        # AD performance benchmarks
│   └── evaluate_transformer.jl        # Competitive evaluation
├── data/
│   ├── wthor/                         # Historical game records
│   └── processed/                     # Training and validation data
├── checkpoints/                       # Model weights and history
├── figures/                           # Training and evaluation plots
├── outputs/                           # Evaluation results
├── test/                              # Unit tests
├── Project.toml                       # Julia dependencies
├── LICENSE
└── README.md
```

## References

1. Blondel, M., & Roulet, V. (2024). [The Elements of Differentiable Programming](https://arxiv.org/abs/2403.14606).
2. Griewank, A., & Walther, A. (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*. Second edition. SIAM.
3. Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
4. Kingma, D. P., & Ba, J. (2014). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
5. [LINMA2472 — Algorithms in Data Science](https://github.com/blegat/LINMA2472).

## Academic context

Developed as part of **LINMA2472 — Algorithms in Data Science** at UCLouvain during the 2026–2027 academic year.

**Author:** Mateus Auza Cruz  

## License

This project is distributed under the [MIT License](LICENSE).
