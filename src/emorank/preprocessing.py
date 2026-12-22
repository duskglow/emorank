"""Neutral-background preprocessing, directional axis fitting, and validation math."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _canonicalize_pc_signs(pcs: np.ndarray) -> np.ndarray:
    """Fix SVD sign ambiguity deterministically using the largest-magnitude entry."""
    if pcs.size == 0:
        return pcs
    out = pcs.copy()
    for i in range(out.shape[0]):
        idx = int(np.argmax(np.abs(out[i])))
        if out[i, idx] < 0:
            out[i] *= -1.0
    return out


def fit_background_preprocessor(
    raw_background: np.ndarray,
    strip_top_pcs: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Fit mean and top-K principal components strictly on neutral background activations.

    Args:
        raw_background: Array of shape (N, D) containing raw hidden states from neutral text.
        strip_top_pcs: Number of leading principal components to remove (K >= 0).

    Returns:
        Tuple of (bg_mean[D], bg_pcs[K, D], explained_variance_ratio[K]).
    """
    arr = np.asarray(raw_background, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(
            f"raw_background must be a 2D array with at least 2 samples; got shape {arr.shape}."
        )
    if strip_top_pcs < 0:
        raise ValueError(f"strip_top_pcs must be >= 0; got {strip_top_pcs}.")
    max_k = min(arr.shape[0] - 1, arr.shape[1])
    if strip_top_pcs > max_k:
        raise ValueError(
            f"strip_top_pcs={strip_top_pcs} exceeds maximum valid rank {max_k} for shape {arr.shape}."
        )

    bg_mean = arr.mean(axis=0)
    centered = arr - bg_mean

    if strip_top_pcs == 0:
        bg_pcs = np.zeros((0, arr.shape[1]), dtype=np.float32)
        return bg_mean.astype(np.float32), bg_pcs, []

    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    pcs = _canonicalize_pc_signs(vt[:strip_top_pcs])

    total_var = float(np.sum(singular_values**2))
    if total_var > EPS:
        evr = [float((sv**2) / total_var) for sv in singular_values[:strip_top_pcs]]
    else:
        evr = [0.0 for _ in range(strip_top_pcs)]

    return bg_mean.astype(np.float32), pcs.astype(np.float32), evr


def apply_background_preprocessor(
    vectors: np.ndarray,
    bg_mean: np.ndarray,
    bg_pcs: np.ndarray,
) -> np.ndarray:
    """Apply neutral-background preprocessing: mean-center -> strip top K PCs -> L2 normalize."""
    arr = np.asarray(vectors, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")

    mean = np.asarray(bg_mean, dtype=np.float64)
    pcs = np.asarray(bg_pcs, dtype=np.float64)

    if arr.shape[1] != mean.shape[0]:
        raise ValueError(
            f"Hidden size mismatch: vectors have dim {arr.shape[1]}, bg_mean has dim {mean.shape[0]}."
        )

    centered = arr - mean
    if pcs.size > 0:
        if pcs.ndim != 2 or pcs.shape[1] != arr.shape[1]:
            raise ValueError(
                f"bg_pcs shape {pcs.shape} incompatible with vector dim {arr.shape[1]}."
            )
        projected = centered - (centered @ pcs.T) @ pcs
    else:
        projected = centered

    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    normalized = projected / np.maximum(norms, EPS)
    result = normalized.astype(np.float32)
    return result[0] if was_1d else result


def fit_contrastive_axis(
    neg_vectors: np.ndarray,
    pos_vectors: np.ndarray,
    bg_pcs: np.ndarray | None = None,
    normalize_pairs: bool = True,
) -> np.ndarray:
    """Fit a unit-normalized contrastive axis vector via difference-in-means on preprocessed states.

    When `normalize_pairs=True` (default), each topic-matched pair difference
    `(pos_i - neg_i)` is projected orthogonal to `bg_pcs` and L2-normalized before
    averaging so individual outlier pairs cannot dominate the axis direction.
    """
    neg = np.asarray(neg_vectors, dtype=np.float64)
    pos = np.asarray(pos_vectors, dtype=np.float64)
    if neg.ndim != 2 or pos.ndim != 2 or neg.shape != pos.shape:
        raise ValueError(
            f"neg_vectors {neg.shape} and pos_vectors {pos.shape} must be matching 2D arrays."
        )
    if neg.shape[0] == 0:
        raise ValueError("Cannot fit axis from zero contrastive pairs.")

    diffs = pos - neg
    if bg_pcs is not None and bg_pcs.size > 0:
        pcs = np.asarray(bg_pcs, dtype=np.float64)
        diffs = diffs - (diffs @ pcs.T) @ pcs

    if normalize_pairs:
        pair_norms = np.linalg.norm(diffs, axis=1, keepdims=True)
        valid = pair_norms.ravel() >= EPS
        if not np.any(valid):
            raise ValueError("Degenerate contrastive axis: all pair differences have near-zero norm.")
        diffs = diffs[valid] / pair_norms[valid]

    direction = np.mean(diffs, axis=0)
    if bg_pcs is not None and bg_pcs.size > 0:
        pcs = np.asarray(bg_pcs, dtype=np.float64)
        direction = direction - (direction @ pcs.T) @ pcs

    norm = float(np.linalg.norm(direction))
    if norm < EPS:
        raise ValueError("Degenerate contrastive axis: mean difference vector has near-zero norm.")
    return (direction / norm).astype(np.float32)


def score_vectors(
    preprocessed_vectors: np.ndarray,
    axis_vectors: dict[str, np.ndarray],
    axis_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute directional dot products (h_l @ v_axis) for all requested axes."""
    names = list(axis_vectors.keys()) if axis_names is None else list(axis_names)
    if not names:
        return {}

    vecs = np.asarray(preprocessed_vectors, dtype=np.float64)
    if vecs.ndim == 1:
        vecs = vecs[None, :]
    matrix = np.stack([np.asarray(axis_vectors[name], dtype=np.float64) for name in names], axis=0)
    # Shape: (num_chunks, num_axes)
    dots = vecs @ matrix.T
    return {name: dots[:, idx] for idx, name in enumerate(names)}


def aggregate_chunk_scores(scores: np.ndarray, chunks: list[str]) -> dict[str, float | int | str]:
    """Aggregate per-chunk scores into max, p90, mean, top_chunk_index, and top_chunk."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] == 0 or arr.shape[0] != len(chunks):
        raise ValueError(
            f"scores length ({arr.shape}) must match non-empty chunks length ({len(chunks)})."
        )
    top_idx = int(np.argmax(arr))
    return {
        "max": round(float(arr[top_idx]), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "top_chunk_index": top_idx,
        "top_chunk": chunks[top_idx],
    }


def compute_roc_auc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC with tie handling (pure NumPy)."""
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    if neg.size == 0 or pos.size == 0:
        raise ValueError("Both neg_scores and pos_scores must be non-empty.")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)))


def compute_pair_accuracy(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Fraction of topic-matched pairs where score(positive) > score(negative)."""
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    if neg.shape != pos.shape or neg.size == 0:
        raise ValueError("neg_scores and pos_scores must be non-empty arrays of equal length.")
    return float(np.mean((pos > neg).astype(np.float64) + 0.5 * (pos == neg).astype(np.float64)))


def evaluate_axis_cv(
    neg_train: np.ndarray,
    pos_train: np.ndarray,
    bg_pcs: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[float, float]:
    """Run pair-grouped K-fold cross-validation over training pairs and return (mean_auc, std_auc)."""
    n_pairs = neg_train.shape[0]
    if n_pairs < 2:
        raise ValueError("Need at least 2 training pairs for cross-validation.")
    folds = min(n_splits, n_pairs)

    rng = np.random.default_rng(seed)
    indices = np.arange(n_pairs)
    rng.shuffle(indices)
    fold_indices = np.array_split(indices, folds)

    aucs: list[float] = []
    for fold_idx in range(folds):
        val_idx = fold_indices[fold_idx]
        train_idx = np.concatenate([fold_indices[j] for j in range(folds) if j != fold_idx])
        v_fold = fit_contrastive_axis(neg_train[train_idx], pos_train[train_idx], bg_pcs=bg_pcs)
        neg_val_scores = neg_train[val_idx].astype(np.float64) @ v_fold.astype(np.float64)
        pos_val_scores = pos_train[val_idx].astype(np.float64) @ v_fold.astype(np.float64)
        aucs.append(compute_roc_auc(neg_val_scores, pos_val_scores))

    return float(np.mean(aucs)), float(np.std(aucs))


def evaluate_random_unit_control(
    neg_held_out: np.ndarray,
    pos_held_out: np.ndarray,
    bg_pcs: np.ndarray | None = None,
    n_trials: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Evaluate norm-matched random unit vectors on held-out pairs as a null control.

    Random vectors are sampled isotropically, projected into the orthogonal complement
    of bg_pcs (matching the active subspace of real axes), and L2-normalized.

    Returns:
        Tuple of (roc_auc_mean, roc_auc_std, mean_gap).
    """
    neg = np.asarray(neg_held_out, dtype=np.float64)
    pos = np.asarray(pos_held_out, dtype=np.float64)
    dim = neg.shape[1]

    rng = np.random.default_rng(seed)
    rand_vecs = rng.standard_normal((n_trials, dim))
    if bg_pcs is not None and bg_pcs.size > 0:
        pcs = np.asarray(bg_pcs, dtype=np.float64)
        rand_vecs = rand_vecs - (rand_vecs @ pcs.T) @ pcs
    norms = np.linalg.norm(rand_vecs, axis=1, keepdims=True)
    rand_vecs = rand_vecs / np.maximum(norms, EPS)

    neg_proj = neg @ rand_vecs.T  # (N_held, n_trials)
    pos_proj = pos @ rand_vecs.T

    aucs = [compute_roc_auc(neg_proj[:, t], pos_proj[:, t]) for t in range(n_trials)]
    gaps = np.mean(pos_proj, axis=0) - np.mean(neg_proj, axis=0)
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(gaps))


def compute_pairwise_cosine_matrix(
    axis_vectors: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute pairwise cosine similarity matrix across all axis vectors."""
    names = sorted(axis_vectors.keys())
    matrix: dict[str, dict[str, float]] = {}
    for name_a in names:
        va = np.asarray(axis_vectors[name_a], dtype=np.float64)
        na = max(float(np.linalg.norm(va)), EPS)
        row: dict[str, float] = {}
        for name_b in names:
            vb = np.asarray(axis_vectors[name_b], dtype=np.float64)
            nb = max(float(np.linalg.norm(vb)), EPS)
            cos = float(np.dot(va, vb) / (na * nb))
            row[name_b] = round(cos, 6)
        matrix[name_a] = row
    return matrix
