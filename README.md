# Cascade Vocabulary Decoding

A multi-stage approximate nearest-neighbor search over the vocabulary embedding matrix, designed to speed up next-token decoding by avoiding a full dot product over all ~50K tokens at each step.

## Motivation

Standard LLM decoding requires computing a dot product between the hidden state and every row of the vocabulary embedding matrix at every token step. For large vocabularies this is the dominant cost. This project explores a **funnel / cascade** approach: use only a small prefix of each embedding to quickly prune most candidates, then progressively use more dimensions on a shrinking pool until the true top-k remains.

## How It Works

The vocabulary embedding matrix is searched in multiple stages, each using a larger prefix of the embedding dimensions:

| Stage | Dims used | Candidates in | Candidates out |
|-------|-----------|--------------|----------------|
| 1 | 64 | 50,000 | 10,000 |
| 2 | 256 | 10,000 | 2,000 |
| 3 | 2048 (full) | 2,000 | final top-k |

At each stage, a partial dot product `hidden_state[:d] @ vocab_matrix[:, :d].T` is computed and the top-k scores are kept. Because the partial dot product is a lower-dimensional operation, early stages are much cheaper than a full matrix multiply.

The key question the project investigates is **recall**: does the ground-truth token (and its top-10 neighbors) survive each pruning stage? This is visualized as a heatmap (`plt.imshow`, `bwr` colormap) where x = example, y = rank-in-top-10, and color = the stage at which that token was eliminated (or survived to the end).

A complementary approach in `semantic_clustering.ipynb` replaces dimension-prefix pruning with **K-means cluster membership**: the vocabulary is clustered in embedding space, the hidden state is assigned to its nearest cluster, and only that cluster's tokens are scored in full.

## Files

```
cascade-vocabulary-decoding/
├── cascade_decoding.ipynb     Multi-stage funnel decoding implementation and recall analysis;
│                              includes the pipeline() and stage() functions, the tracker that
│                              records at which stage each top-10 ground-truth token is lost,
│                              and the bwr heatmap visualization
└── semantic_clustering.ipynb  K-means clustering of vocabulary embeddings; t-SNE visualization
                               of the embedding space; 2-stage cluster-based decoding using the
                               teacher model's lm_head weights
```

> **Note:** Cell outputs have been stripped from both notebooks as the embedded tensors exceeded GitHub's 100 MB file size limit. Re-run against your model checkpoints to reproduce the figures.
