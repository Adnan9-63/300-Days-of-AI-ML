# Deep Learning from Scratch (`05_dl_from_scratch`)

Low-level implementations of automatic differentiation, language modeling architectures, backpropagation internals, and tokenization built directly from Python/PyTorch tensor primitives without high-level training abstractions.

## Implemented Work

| Stage | Path | Status | Details |
| :--- | :--- | :--- | :--- |
| 01 — Autograd Engine | [01_autograd_engine/micrograd_from_scratch.ipynb](01_autograd_engine/micrograd_from_scratch.ipynb) | **In Progress** | Covers numerical slope verification (`f(x) = 3x^2 - 4x + 5`), multi-variable partial slopes, scalar `Value` wrapper (`_prev`, `_op`, `label`, `__add__`, `__mul__`), memory-trace notes, and Graphviz SVG DAG rendering via `trace()` / `draw_dot(L)`. Next: `_backward` closures, topological sort `backward()`, `tanh`, and `Neuron`/`Layer`/`MLP`. |

## Planned Roadmap

Stages `02` through `07` will be added here as each implementation is completed:

| Stage | Topic | Planned Scope |
| :--- | :--- | :--- |
| `02` | Bigram Language Model | Character-level bigram probabilities, bigram counting, negative log-likelihood / cross-entropy loss, single-layer neural bigram model |
| `03` | MLP Architecture | Character embeddings, hidden `tanh` layer, context window modeling, train/val/test split tuning |
| `04` | Backprop & BatchNorm | Kaiming init, activation/gradient health diagnostics, Batch Normalization forward/backward math |
| `05` | WaveNet Architecture | Hierarchical dilated causal convolutions / tree-structured sequence blocks |
| `06` | Transformer / GPT | Self-attention, multi-head causal attention, positional embeddings, transformer blocks |
| `07` | BPE Tokenizer | Byte Pair Encoding merge table construction and custom corpus encoding/decoding |

## Stack
- Python 3.13, `numpy`, `matplotlib`, `graphviz`
