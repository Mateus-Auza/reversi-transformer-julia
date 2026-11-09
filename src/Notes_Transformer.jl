# Notes - Transformers

# Transformer architecture:
# Decoder-only Transformer that predicts the next move from previous moves - as seen in the course
"""
1. Token embedding + positional embedding
2. 2 layers of transformer blocks, each consisting of:
    - Multi-head self-attention
    - Feed-forward network
    - Layer normalization and residual connections

3. Output layer: Linear output layer

4. Select highest-scoring legal move

"""