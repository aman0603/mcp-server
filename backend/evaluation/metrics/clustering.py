"""Document clustering metrics: Silhouette, ARI, NMI, Davies-Bouldin, Noise Ratio."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_clustering_metrics(
    embeddings: np.ndarray,
    predicted_labels: Sequence[int],
    true_labels: Sequence[str | int] | None = None,
) -> dict[str, float]:
    """Evaluate clustering quality using internal and external cluster validity metrics."""
    n_total = len(predicted_labels)
    if n_total == 0:
        return {
            "silhouette_score": 0.0,
            "davies_bouldin_index": 0.0,
            "adjusted_rand_index": 0.0,
            "normalized_mutual_info": 0.0,
            "noise_ratio": 0.0,
            "num_clusters": 0.0,
        }

    pred_arr = np.asarray(predicted_labels)
    noise_count = int(np.sum(pred_arr == -1))
    noise_ratio = noise_count / n_total

    non_noise_mask = pred_arr != -1
    non_noise_labels = pred_arr[non_noise_mask]
    unique_clusters = set(int(x) for x in non_noise_labels)

    sil = 0.0
    dbi = 0.0
    if len(unique_clusters) >= 2 and int(np.sum(non_noise_mask)) > len(unique_clusters):
        valid_emb = embeddings[non_noise_mask]
        sil = float(silhouette_score(valid_emb, non_noise_labels))
        dbi = float(davies_bouldin_score(valid_emb, non_noise_labels))

    ari = 0.0
    nmi = 0.0
    if true_labels is not None and len(true_labels) == n_total:
        ari = float(adjusted_rand_score(true_labels, pred_arr))
        nmi = float(normalized_mutual_info_score(true_labels, pred_arr))

    return {
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(dbi, 4),
        "adjusted_rand_index": round(ari, 4),
        "normalized_mutual_info": round(nmi, 4),
        "noise_ratio": round(noise_ratio, 4),
        "num_clusters": float(len(unique_clusters)),
    }
