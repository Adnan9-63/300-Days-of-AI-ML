# NumPy Practice (`numpy_practice`)

Working through the [rougier/numpy-100](https://github.com/rougier/numpy-100) exercise set in [numpy_100_q01_to_q27.ipynb](numpy_100_q01_to_q27.ipynb) to build fluency with vectorization, memory layout, broadcasting, and array indexing.

## Progress

| File | Range Covered | Status | Notes |
| :--- | :--- | :--- | :--- |
| [numpy_100_q01_to_q27.ipynb](numpy_100_q01_to_q27.ipynb) | Questions 1 – 27 | In Progress | Covers array creation, memory size (`nbytes`), reversing, non-zero indexing, border/checkerboard slicing, normalization, `@` / `np.matmul`, and integer/float semantics |

## Highlights from Completed Exercises (Q1–Q27)
- **Array Construction & Indexing:** Zero/null vectors, range stepping, index reversal, non-zero element queries (`np.nonzero`), diagonal/offset matrices, and `5x5` row/column slicing.
- **Numerical & Linear Algebra Ops:** `5x3` by `3x2` matrix multiplication via both `np.matmul` and `@`, in-place conditional negation (`Z[(3 < Z) & (Z < 8)] *= -1`), and comparing Python built-in `sum(range(5), -1)` (`9`) vs. `numpy.sum(range(5), -1)` (`10`).
- **Q27 Expression Edge Case:** Evaluating `Z**Z` in Q27 raises `ValueError: Integers to negative integer powers are not allowed.` because Q25 negated elements `4, 5, 6, 7` in `Z` earlier in the notebook, illustrating NumPy's strict integer power rule on negative exponents alongside chained-comparison array ambiguity (`Z < Z > Z`).
