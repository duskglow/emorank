# EmoRank Calibration Report

## Bundle Summary

- **Bundle Artifact:** `emorank_qwen2.5-0.5b_L12_v1.npz`
- **Model:** `Qwen/Qwen2.5-0.5B`
- **Layer Index:** `12` (hidden size: `896`)
- **Calibration Version:** `v1`
- **Neutral Background Sentences:** `54`
- **Stripped Background PCs (`K`):** `2` (PC1=14.08%, PC2=8.96%)
- **Calibrated At (UTC):** `2026-12-22T20:51:07+00:00`

## Axis Validation Metrics

| Axis | Polarity (`-` ↔ `+`) | Pairs (Train / Held) | Held-Out ROC-AUC | Pair Acc | 5-Fold CV AUC | Held-Out Gap (`+` − `-`) | Random Unit Control AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frustration` | cooperative / warm / appreciative ↔ frustrated / curt / annoyed | 26 / 12 | **1.0000** | 100.0% | 1.0000 ± 0.0000 | +0.5994 (-0.385 → +0.215) | 0.5061 ± 0.2544 |
| `refusal` | approval / agreement / happy to help ↔ refusal / rejection / cannot accommodate | 26 / 12 | **1.0000** | 100.0% | 1.0000 ± 0.0000 | +0.4935 (-0.173 → +0.321) | 0.4948 ± 0.2041 |
| `urgency` | casual FYI / no rush ↔ urgent / deadline-critical / escalating | 26 / 12 | **1.0000** | 100.0% | 1.0000 ± 0.0000 | +0.6009 (-0.215 → +0.386) | 0.5083 ± 0.2372 |

## Pairwise Axis Cosine Similarity (Orthogonality Check)

| Axis | `frustration` | `refusal` | `urgency` |
| :--- | :---: | :---: | :---: |
| `frustration` | +1.0000 | +0.4828 | +0.0453 |
| `refusal` | +0.4828 | +1.0000 | +0.2282 |
| `urgency` | +0.0453 | +0.2282 | +1.0000 |

- **Max off-diagonal |cosine|:** `0.4828`
- **Mean off-diagonal |cosine|:** `0.2521`

## Methodology Notes

1. **Neutral-Background Preprocessor:** `bg_mean` and the top-`K` principal components are fitted exclusively on `config/background_neutral.json` so tonal axis variance is never absorbed by PCA.
2. **Strict Train / Held-Out Split:** Axis vectors are computed as unit-normalized difference-in-means solely from `train_pairs`, then evaluated on disjoint topic-matched `held_out_pairs`.
3. **Null Control:** Each axis is benchmarked against 200 norm-matched random unit vectors projected into the same orthogonal complement of `bg_pcs`.
