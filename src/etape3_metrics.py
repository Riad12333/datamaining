"""Métriques d'évaluation pour l'Étape 3 (dans l'espace standardisé commun à 36 variables)."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Indice de Dunn : min distance inter-clusters / max diamètre intra-cluster.

    Les points de bruit (label == -1) sont exclus. Retourne NaN si < 2 clusters.
    """
    unique = [c for c in np.unique(labels) if c != -1]
    if len(unique) < 2:
        return float("nan")

    clusters = [X[labels == c] for c in unique]
    # Diamètre max intra-cluster
    max_diam = 0.0
    for pts in clusters:
        if len(pts) < 2:
            continue
        d_mat = cdist(pts, pts, metric="euclidean")
        diam = float(d_mat.max())
        if diam > max_diam:
            max_diam = diam

    if max_diam <= 1e-12:
        return float("nan")

    # Distance min inter-clusters
    min_inter = float("inf")
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d_ij = cdist(clusters[i], clusters[j], metric="euclidean")
            m = float(d_ij.min())
            if m < min_inter:
                min_inter = m

    return float(min_inter / max_diam)


def compute_dbcv(X: np.ndarray, labels: np.ndarray, max_points: int = 1800, seed: int = 42) -> float:
    """DBCV (Moulavi et al., 2014) numériquement stable en haute dimension via logsumexp.

    Pour rester rapide sur > 1800 points (MST O(N^2)), applique un sous-échantillonnage
    stratifié déterministe préservant les proportions des clusters et du bruit.
    Retourne un score dans [-1, 1] (plus élevé = meilleur).
    """
    if len(labels) > max_points:
        rng = np.random.default_rng(seed)
        keep_idx = []
        for lbl in np.unique(labels):
            idx = np.where(labels == lbl)[0]
            n_take = max(min(len(idx), 15), int(round(max_points * len(idx) / len(labels))))
            if n_take >= len(idx):
                keep_idx.append(idx)
            else:
                keep_idx.append(rng.choice(idx, size=n_take, replace=False))
        sel = np.concatenate(keep_idx)
        X = X[sel]
        labels = labels[sel]

    n_total = len(labels)
    d = X.shape[1]
    unique = [c for c in np.unique(labels) if c != -1]
    if len(unique) < 2:
        return -1.0

    cluster_info = []
    for c in unique:
        idx = np.where(labels == c)[0]
        pts = X[idx]
        n_c = len(pts)
        if n_c < 2:
            # Cluster singleton : validité nulle / dégénérée
            cluster_info.append({
                "size": n_c,
                "pts": pts,
                "core": np.zeros(n_c, dtype=float),
                "internal_mask": np.ones(n_c, dtype=bool),
                "dsc": float("inf"),
            })
            continue

        dist = cdist(pts, pts, metric="euclidean")
        np.fill_diagonal(dist, np.inf)
        # log(a_pts(x)) = -1/d * (logsumexp(-d * log(dist)) - log(n_c - 1))
        log_d = np.log(np.maximum(dist, 1e-12))
        log_sum = logsumexp(-d * log_d, axis=1)
        log_core = -(1.0 / d) * (log_sum - np.log(n_c - 1))
        core = np.exp(log_core)

        # Mutual reachability distance dans C
        np.fill_diagonal(dist, 0.0)
        core_max = np.maximum(core[:, None], core[None, :])
        mreach = np.maximum(core_max, dist)
        np.fill_diagonal(mreach, 0.0)

        mst = minimum_spanning_tree(mreach).toarray()
        mst_sym = mst + mst.T
        degrees = np.count_nonzero(mst_sym > 0, axis=1)
        internal_mask = degrees > 1
        if not np.any(internal_mask):
            internal_mask = np.ones(n_c, dtype=bool)

        sub_mst = mst_sym[np.ix_(internal_mask, internal_mask)]
        dsc = float(sub_mst.max()) if sub_mst.size > 0 and sub_mst.max() > 0 else float(mst_sym.max())
        cluster_info.append({
            "size": n_c,
            "pts": pts,
            "core": core,
            "internal_mask": internal_mask,
            "dsc": dsc,
        })

    # Séparation entre clusters et validité
    n_c_list = len(cluster_info)
    dbcv_sum = 0.0
    for i in range(n_c_list):
        ci = cluster_info[i]
        if ci["size"] < 2 or not np.isfinite(ci["dsc"]):
            continue
        pts_i = ci["pts"][ci["internal_mask"]]
        core_i = ci["core"][ci["internal_mask"]]
        min_dsp = float("inf")
        for j in range(n_c_list):
            if i == j:
                continue
            cj = cluster_info[j]
            pts_j = cj["pts"][cj["internal_mask"]]
            core_j = cj["core"][cj["internal_mask"]]
            d_ij = cdist(pts_i, pts_j, metric="euclidean")
            c_ij = np.maximum(core_i[:, None], core_j[None, :])
            mreach_ij = np.maximum(c_ij, d_ij)
            dsp = float(mreach_ij.min())
            if dsp < min_dsp:
                min_dsp = dsp

        denom = max(min_dsp, ci["dsc"])
        vc = (min_dsp - ci["dsc"]) / denom if denom > 1e-12 else 0.0
        dbcv_sum += (ci["size"] / n_total) * vc

    return float(dbcv_sum)


def build_spatial_neighbors(coords: np.ndarray, step: float = 0.2) -> list[np.ndarray]:
    """Construit la liste des indices des 8 voisins géographiques (grille 0.2°) pour chaque point."""
    lat_idx = np.round(coords[:, 0] / step).astype(int)
    lon_idx = np.round(coords[:, 1] / step).astype(int)
    lookup = {(int(la), int(lo)): i for i, (la, lo) in enumerate(zip(lat_idx, lon_idx))}
    neighbors: list[np.ndarray] = []
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for la, lo in zip(lat_idx, lon_idx):
        nbrs = []
        for dla, dlo in offsets:
            j = lookup.get((int(la) + dla, int(lo) + dlo))
            if j is not None:
                nbrs.append(j)
        neighbors.append(np.array(nbrs, dtype=int))
    return neighbors


def compute_spatial_coherence(labels: np.ndarray, neighbors: list[np.ndarray]) -> float:
    """Part moyenne des 8 voisins géographiques appartenant au même cluster (hors bruit)."""
    same_total = 0
    pair_total = 0
    for i, nbrs in enumerate(neighbors):
        if len(nbrs) == 0:
            continue
        li = labels[i]
        pair_total += len(nbrs)
        if li != -1:
            same_total += int(np.sum(labels[nbrs] == li))
    return float(same_total / pair_total) if pair_total > 0 else float("nan")


def compute_inertia_36d(X_eval: np.ndarray, labels: np.ndarray) -> float:
    """Inertie (somme des carrés intra-cluster) calculée dans l'espace commun 36D.

    Définie pour les partitions sans bruit (K-Means, AGNES, AE-KMeans) ; NaN si bruit présent (DBSCAN).
    """
    if np.any(labels == -1):
        return float("nan")
    unique = np.unique(labels)
    if len(unique) < 2:
        return float("nan")
    inertia = 0.0
    for c in unique:
        pts = X_eval[labels == c]
        centroid = pts.mean(axis=0, keepdims=True)
        inertia += float(np.sum((pts - centroid) ** 2))
    return float(inertia)


def compute_cluster_metrics(
    X_eval: np.ndarray,
    labels: np.ndarray,
    neighbors: list[np.ndarray],
) -> dict[str, float]:
    """Calcule toutes les métriques internes et spatiales dans l'espace commun X_eval (36D)."""
    n = len(labels)
    noise_mask = labels == -1
    bruit = float(noise_mask.mean())
    valid_labels = labels[~noise_mask]
    unique_valid = np.unique(valid_labels)
    n_clusters = int(len(unique_valid))

    if n_clusters > 0:
        _, counts = np.unique(valid_labels, return_counts=True)
        plus_petit_n = int(counts.min())
        plus_petit_part = float(counts.min() / n)
        plus_gros_part = float(counts.max() / n)
    else:
        plus_petit_n = 0
        plus_petit_part = 0.0
        plus_gros_part = 0.0

    if n_clusters >= 2 and len(valid_labels) > n_clusters:
        X_v = X_eval[~noise_mask]
        sil = float(silhouette_score(X_v, valid_labels))
        db = float(davies_bouldin_score(X_v, valid_labels))
        ch = float(calinski_harabasz_score(X_v, valid_labels))
        dunn = compute_dunn_index(X_eval, labels)
        dbcv = compute_dbcv(X_eval, labels)
    else:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")
        dunn = float("nan")
        dbcv = -1.0

    coh = compute_spatial_coherence(labels, neighbors)
    inertia_36 = compute_inertia_36d(X_eval, labels)
    return {
        "n_clusters": n_clusters,
        "bruit": bruit,
        "plus_petit_cluster_n": plus_petit_n,
        "plus_petit_cluster_part": plus_petit_part,
        "plus_gros_cluster_part": plus_gros_part,
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "dunn": dunn,
        "dbcv": dbcv,
        "inertie": inertia_36,
        "coherence_spatiale": coh,
    }
