"""Phase 1 : Réglage des 4 algorithmes sur 2015 (fraîche) et 2021 (chaude), hors bug ECMWF."""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import clustering as cl
from . import config as C
from . import etape3_metrics as em
from . import style as S

TUNING_YEARS = (2015, 2021)
AE_SEEDS = (42, 43, 44, 45, 46)


def load_standardized_abc() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Charge unsupervised.parquet et applique une standardisation globale sur A+B+C (36 vars)."""
    df = pd.read_parquet(C.FILE_UNSUPERVISED)
    cols = cl.feature_columns(df, "A+B+C")
    for forbidden in ("latitude", "longitude", "year"):
        assert forbidden not in cols, f"Colonne interdite dans les entrées : {forbidden}"
    X_all = StandardScaler().fit_transform(df[cols].to_numpy(dtype=float))
    return df, X_all, cols


def train_autoencoder_with_val(
    X: np.ndarray,
    bottleneck: int,
    hidden_layers: tuple[int, ...] = (32,),
    seed: int = C.RANDOM_STATE,
    max_epochs: int = 120,
    patience: int = 12,
) -> tuple[np.ndarray, dict]:
    """Entraîne un auto-encodeur PyTorch avec split train/val 80/20 et retourne Z + courbes."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch (torch) est requis pour l'AutoEncoder-KMeans. "
            "Installez les dépendances via `pip install -r requirements.txt`."
        ) from exc

    if bottleneck >= X.shape[1]:
        raise ValueError(
            f"Le goulot ({bottleneck}) doit être strictement inférieur à la dimension d'entrée ({X.shape[1]})."
        )

    torch.manual_seed(seed)
    np.random.seed(seed)

    idx_tr, idx_va = train_test_split(np.arange(len(X)), test_size=0.2, random_state=seed)
    X_tr = torch.tensor(X[idx_tr], dtype=torch.float32)
    X_va = torch.tensor(X[idx_va], dtype=torch.float32)
    X_all_t = torch.tensor(X, dtype=torch.float32)

    n_in = X.shape[1]
    enc_layers: list[nn.Module] = []
    in_dim = n_in
    for h in hidden_layers:
        enc_layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
        in_dim = h
    enc_layers.append(nn.Linear(in_dim, bottleneck))
    encoder = nn.Sequential(*enc_layers)

    dec_layers: list[nn.Module] = [nn.ReLU()]
    in_dim = bottleneck
    for h in reversed(hidden_layers):
        dec_layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
        in_dim = h
    dec_layers.append(nn.Linear(in_dim, n_in))
    decoder = nn.Sequential(*dec_layers)

    model = nn.Sequential(encoder, decoder)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    n_tr = len(X_tr)
    batch_size = 256
    best_val = float("inf")
    best_state = None
    wait = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss = 0.0
        for start in range(0, n_tr, batch_size):
            batch = X_tr[perm[start : start + batch_size]]
            opt.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(batch)
        tr_loss /= n_tr

        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(X_va), X_va).item())

        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        Z = encoder(X_all_t).numpy()
        mse_tr = float(loss_fn(model(X_tr), X_tr).item())
        mse_va = float(loss_fn(model(X_va), X_va).item())
        mse_all = float(loss_fn(model(X_all_t), X_all_t).item())

    return Z, {
        "mse_train": mse_tr,
        "mse_val": mse_va,
        "mse_all": mse_all,
        "epochs_run": len(history),
        "history": history,
    }


def tune_kmeans(df: pd.DataFrame, X_all: np.ndarray) -> pd.DataFrame:
    """Réglage K-Means : k=2..8, init=(k-means++, random), n_init=(1, 10, 30) sur 2015 et 2021."""
    rows = []
    for year in TUNING_YEARS:
        X = X_all[(df["year"] == year).to_numpy()]
        for k in range(2, 9):
            for init in ("k-means++", "random"):
                for n_init in (1, 10, 30):
                    t0 = time.perf_counter()
                    km = KMeans(n_clusters=k, init=init, n_init=n_init, random_state=C.RANDOM_STATE)
                    labels = km.fit_predict(X)
                    elapsed = time.perf_counter() - t0

                    # Stabilité sur 5 graines
                    seed_labels = [labels]
                    for s in AE_SEEDS[1:]:
                        seed_labels.append(
                            KMeans(n_clusters=k, init=init, n_init=n_init, random_state=s).fit_predict(X)
                        )
                    aris = [
                        adjusted_rand_score(seed_labels[i], seed_labels[j])
                        for i in range(len(seed_labels))
                        for j in range(i + 1, len(seed_labels))
                    ]
                    _, counts = np.unique(labels, return_counts=True)
                    rows.append({
                        "year": year,
                        "k": k,
                        "init": init,
                        "n_init": n_init,
                        "inertie": float(km.inertia_),
                        "silhouette": float(silhouette_score(X, labels)),
                        "davies_bouldin": float(davies_bouldin_score(X, labels)),
                        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
                        "ari_stabilite": float(np.mean(aris)),
                        "plus_petit_cluster_part": float(counts.min() / len(X)),
                        "plus_gros_cluster_part": float(counts.max() / len(X)),
                        "temps_s": float(elapsed),
                    })
    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES / "03_01_reglage_kmeans.csv", index=False)
    return out


def tune_agnes(df: pd.DataFrame, X_all: np.ndarray) -> pd.DataFrame:
    """Réglage AGNES : linkage=(ward, average, complete, single), k=2..8 sur 2015 et 2021."""
    rows = []
    for year in TUNING_YEARS:
        X = X_all[(df["year"] == year).to_numpy()]
        d_vec = pdist(X, metric="euclidean")
        for lnk in ("ward", "average", "complete", "single"):
            t0 = time.perf_counter()
            Z = linkage(d_vec, method=lnk)
            t_link = time.perf_counter() - t0
            coph_r, _ = cophenet(Z, d_vec)
            for k in range(2, 9):
                labels = fcluster(Z, t=k, criterion="maxclust") - 1
                _, counts = np.unique(labels, return_counts=True)
                min_n = int(counts.min())
                max_n = int(counts.max())
                min_part = float(min_n / len(X))
                max_part = float(max_n / len(X))
                degen = bool(min_part < 0.02)
                rows.append({
                    "year": year,
                    "linkage": lnk,
                    "k": k,
                    "cophenet_r": float(coph_r),
                    "plus_petit_cluster_n": min_n,
                    "plus_petit_cluster_part": min_part,
                    "plus_gros_cluster_n": max_n,
                    "plus_gros_cluster_part": max_part,
                    "est_degenere": degen,
                    "silhouette": float(silhouette_score(X, labels)),
                    "davies_bouldin": float(davies_bouldin_score(X, labels)),
                    "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
                    "temps_s": float(t_link),
                })
    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES / "03_01_reglage_agnes.csv", index=False)
    return out


def tune_dbscan(df: pd.DataFrame, X_all: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Réglage DBSCAN : min_samples=(5, 10, 20, 40, 72) x grille eps issue des k-distances.

    Sélection via DBCV et contraintes de validité (sans utiliser silhouette).
    """
    rows = []
    kdist_curves: dict[tuple[int, int], np.ndarray] = {}
    quantiles = [0.50, 0.65, 0.75, 0.80, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 0.99]

    for year in TUNING_YEARS:
        X = X_all[(df["year"] == year).to_numpy()]
        for ms in (5, 10, 20, 40, 72):
            nbrs = NearestNeighbors(n_neighbors=ms).fit(X)
            dists, _ = nbrs.kneighbors(X)
            kd = np.sort(dists[:, -1])
            kdist_curves[(year, ms)] = kd
            eps_grid = np.unique(np.round(np.quantile(kd, quantiles), 3))
            for q, eps in zip(quantiles[: len(eps_grid)], eps_grid):
                t0 = time.perf_counter()
                labels = DBSCAN(eps=float(eps), min_samples=ms).fit_predict(X)
                elapsed = time.perf_counter() - t0
                noise = float((labels == -1).mean())
                valid = labels[labels != -1]
                n_cl = int(len(np.unique(valid)))
                if n_cl > 0:
                    _, counts = np.unique(valid, return_counts=True)
                    min_part = float(counts.min() / len(X))
                    max_part = float(counts.max() / len(X))
                else:
                    min_part, max_part = 0.0, 0.0

                is_valid = bool(n_cl >= 2 and noise <= 0.20 and min_part >= 0.02)
                # DBCV uniquement pour les partitions non triviales (evite le cout quadratique sur >30 micro-clusters)
                dbcv = em.compute_dbcv(X, labels) if (2 <= n_cl <= 25 and noise <= 0.50) else float("nan")

                rows.append({
                    "year": year,
                    "min_samples": ms,
                    "quantile_kdist": float(q),
                    "eps": float(eps),
                    "n_clusters": n_cl,
                    "bruit": noise,
                    "plus_petit_cluster_part": min_part,
                    "plus_gros_cluster_part": max_part,
                    "est_valide": is_valid,
                    "dbcv": float(dbcv),
                    "temps_s": float(elapsed),
                })

    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES / "03_01_reglage_dbscan.csv", index=False)
    return out, kdist_curves


def tune_ae_kmeans(df: pd.DataFrame, X_all: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Réglage AE-KMeans : goulot (2,4,6,8,10), couches (32) et (64,32), k=2..8, 5 graines."""
    rows = []
    curve_rows = []
    configs_hidden = [("32", (32,)), ("64-32", (64, 32))]

    for year in TUNING_YEARS:
        X = X_all[(df["year"] == year).to_numpy()]
        for arch_name, hidden in configs_hidden:
            for bn in (2, 4, 6, 8, 10):
                # Entraîner les 5 graines une fois par (year, arch, bn)
                embeddings = []
                mse_tr_list, mse_va_list = [], []
                for s_idx, seed in enumerate(AE_SEEDS):
                    t0 = time.perf_counter()
                    Z, info = train_autoencoder_with_val(X, bottleneck=bn, hidden_layers=hidden, seed=seed)
                    t_ae = time.perf_counter() - t0
                    embeddings.append((Z, t_ae))
                    mse_tr_list.append(info["mse_train"])
                    mse_va_list.append(info["mse_val"])
                    if s_idx == 0:
                        for pt in info["history"]:
                            curve_rows.append({
                                "year": year,
                                "arch": arch_name,
                                "bottleneck": bn,
                                "seed": seed,
                                **pt,
                            })

                for k in range(2, 9):
                    seed_labels = []
                    sils_z, s_36, dbs_36, inertias = [], [], [], []
                    total_t = 0.0
                    for s_idx, seed in enumerate(AE_SEEDS):
                        Z, t_ae = embeddings[s_idx]
                        t1 = time.perf_counter()
                        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed)
                        lab = km.fit_predict(Z)
                        total_t += t_ae + (time.perf_counter() - t1)
                        seed_labels.append(lab)
                        sils_z.append(float(silhouette_score(Z, lab)))
                        s_36.append(float(silhouette_score(X, lab)))
                        dbs_36.append(float(davies_bouldin_score(X, lab)))
                        inertias.append(float(km.inertia_))

                    aris = [
                        adjusted_rand_score(seed_labels[i], seed_labels[j])
                        for i in range(len(seed_labels))
                        for j in range(i + 1, len(seed_labels))
                    ]
                    _, counts = np.unique(seed_labels[0], return_counts=True)
                    rows.append({
                        "year": year,
                        "arch": arch_name,
                        "bottleneck": bn,
                        "k": k,
                        "mse_train_mean": float(np.mean(mse_tr_list)),
                        "mse_val_mean": float(np.mean(mse_va_list)),
                        "silhouette_latent_mean": float(np.mean(sils_z)),
                        "silhouette_36_mean": float(np.mean(s_36)),
                        "davies_bouldin_36_mean": float(np.mean(dbs_36)),
                        "inertie_latent_mean": float(np.mean(inertias)),
                        "ari_5graines": float(np.mean(aris)),
                        "plus_petit_cluster_part": float(counts.min() / len(X)),
                        "temps_moyen_s": float(total_t / len(AE_SEEDS)),
                    })

    df_res = pd.DataFrame(rows)
    df_curves = pd.DataFrame(curve_rows)
    df_res.to_csv(C.TABLES / "03_01_reglage_ae_kmeans.csv", index=False)
    df_curves.to_csv(C.TABLES / "03_01_reglage_ae_courbes.csv", index=False)
    return df_res, df_curves
