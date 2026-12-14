"""Étape 3 : profils annuels pour le clustering (sans latitude, longitude, year).

Instance : un couple (point de grille, année), années complètes 2015-2025.
  A. t2m_01..t2m_12, str_01..str_12
  B. amplitude intra-annuelle (max − min)
  C. anomalie, moyenne mobile 3 ans, écart à l'année précédente, pente cumulée ;
     pour t2m seulement, anomalies d'hiver (mois 12, 1, 2 de la même année)
     et d'été (juin-août), par rapport aux normales 2015-2019.

La dérive OLS sur toute la période est écrite à part (cartes) et n'entre pas
dans le jeu de clustering. _mean, _std et _pente intra-annuelle sont absents.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config as C

VARS = ["t2m", "str"]
KEYS = ["latitude", "longitude", "year"]
YEAR_MIN = 2015
YEAR_MAX = 2025
BASELINE = list(range(2015, 2015 + C.BASELINE_YEARS))  # 2015-2019
HIVER_MONTHS = (12, 1, 2)   # mois de la même année civile, pas DJF météorologique
ETE_MONTHS = (6, 7, 8)
FILE_DERIVE = C.DATA_PROCESSED / "derive_long_terme.parquet"

GROUP_MODES = ("A", "A+B+C", "A+C_t2m")


def _ols_slope(block: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Pente OLS ligne par ligne (vectorisée)."""
    xc = x - x.mean()
    yc = block - block.mean(axis=1, keepdims=True)
    return (yc * xc).sum(axis=1) / float((xc ** 2).sum())


# --------------------------------------------------------------------------
# Préparation des profils annuels
# --------------------------------------------------------------------------
def _monthly_wide(df: pd.DataFrame, var: str) -> pd.DataFrame:
    """Une ligne par (point, année) avec 12 mois. Les années incomplètes sont écartées."""
    wide = df.pivot_table(index=KEYS, columns="month", values=var, aggfunc="mean")
    wide = wide.reindex(columns=list(range(1, 13))).dropna()
    wide.columns = [f"{var}_{m:02d}" for m in range(1, 13)]
    return wide


def _trailing_mean(values: np.ndarray, window: int = 3) -> np.ndarray:
    """Moyenne mobile alignée sur la fin de la fenêtre (min. 1 année)."""
    out = np.empty_like(values, dtype=float)
    csum = np.cumsum(values, axis=1)
    for j in range(values.shape[1]):
        start = max(0, j - window + 1)
        if start == 0:
            out[:, j] = csum[:, j] / (j + 1)
        else:
            out[:, j] = (csum[:, j] - csum[:, start - 1]) / (j - start + 1)
    return out


def _cumulative_slopes(values: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Pente OLS de 2015 jusqu'à l'année courante. 0 si moins de 3 années."""
    out = np.zeros(values.shape, dtype=float)
    for j in range(2, values.shape[1]):
        out[:, j] = _ols_slope(values[:, : j + 1], years[: j + 1].astype(float))
    return out


def _season_mean(wide: pd.DataFrame, var: str, months: tuple[int, ...]) -> pd.Series:
    cols = [f"{var}_{m:02d}" for m in months]
    return wide[cols].mean(axis=1)


def build_year_profiles(df: pd.DataFrame | None = None, write: bool = True) -> pd.DataFrame:
    """Construit les profils (point, année) et, si write, les tables et figures de contrôle."""
    if df is None:
        df = pd.read_parquet(C.FILE_CLEAN)

    work = df.loc[df["year"].between(YEAR_MIN, YEAR_MAX),
                  ["latitude", "longitude", "year", "month", "t2m", "str"]].copy()
    mois_par_annee = work.groupby("year")["month"].nunique()
    incompletes = mois_par_annee[mois_par_annee < 12]
    if len(incompletes):
        raise ValueError(f"Années incomplètes dans {YEAR_MIN}-{YEAR_MAX} : {incompletes.to_dict()}")

    frames = [_monthly_wide(work, var) for var in VARS]
    wide = frames[0].join(frames[1], how="inner")
    n_years = wide.index.get_level_values("year").nunique()
    counts = wide.groupby(["latitude", "longitude"]).size()
    keep = counts[counts == n_years].index
    wide = wide.reset_index()
    wide = wide.set_index(["latitude", "longitude"]).loc[keep].reset_index()

    annual = {}
    for var in VARS:
        cols = [f"{var}_{m:02d}" for m in range(1, 13)]
        block = wide[cols].to_numpy(dtype=float)
        annual[var] = block.mean(axis=1)
        wide[f"{var}_amplitude"] = block.max(axis=1) - block.min(axis=1)

    wide["_t2m_annuel"] = annual["t2m"]
    wide["_str_annuel"] = annual["str"]
    wide["_t2m_hiver"] = _season_mean(wide, "t2m", HIVER_MONTHS)
    wide["_t2m_ete"] = _season_mean(wide, "t2m", ETE_MONTHS)

    wide = wide.sort_values(["latitude", "longitude", "year"]).reset_index(drop=True)
    years = np.sort(wide["year"].unique())
    if list(years) != list(range(YEAR_MIN, YEAR_MAX + 1)):
        raise ValueError(f"Années obtenues {list(years)}, attendu {YEAR_MIN}-{YEAR_MAX}")

    panels = []
    derive_rows = []
    for point, g in wide.groupby(["latitude", "longitude"], sort=False):
        g = g.sort_values("year")
        if not np.array_equal(g["year"].to_numpy(), years):
            continue
        panels.append(g)
    wide = pd.concat(panels, ignore_index=True)

    # Matrices (n_points, n_années), années croissantes, même ordre de points.
    order = wide[["latitude", "longitude"]].drop_duplicates()
    wide = order.merge(wide, on=["latitude", "longitude"], how="left")
    wide = wide.sort_values(["latitude", "longitude", "year"]).reset_index(drop=True)
    n_pts = len(order)
    n_y = len(years)

    def _mat(col: str) -> np.ndarray:
        return wide[col].to_numpy(dtype=float).reshape(n_pts, n_y)

    t2m_m = _mat("_t2m_annuel")
    str_m = _mat("_str_annuel")
    base_idx = [i for i, y in enumerate(years) if int(y) in BASELINE]

    feat = wide[KEYS].copy()
    for var in VARS:
        for m in range(1, 13):
            feat[f"{var}_{m:02d}"] = wide[f"{var}_{m:02d}"].to_numpy()
        feat[f"{var}_amplitude"] = wide[f"{var}_amplitude"].to_numpy()

    for var, mat in (("t2m", t2m_m), ("str", str_m)):
        normale = mat[:, base_idx].mean(axis=1, keepdims=True)
        anom = mat - normale
        feat[f"{var}_anom"] = anom.ravel()
        feat[f"{var}_anom_mm3"] = _trailing_mean(anom, 3).ravel()
        delta = np.zeros_like(mat)
        delta[:, 1:] = mat[:, 1:] - mat[:, :-1]
        feat[f"{var}_delta_an"] = delta.ravel()
        feat[f"{var}_pente_cum"] = _cumulative_slopes(mat, years).ravel()
        derive = _ols_slope(mat, years.astype(float))
        derive_rows.append(pd.Series(derive, name=f"{var}_derive"))

    hiver = _mat("_t2m_hiver")
    ete = _mat("_t2m_ete")
    feat["t2m_anom_hiver"] = (hiver - hiver[:, base_idx].mean(axis=1, keepdims=True)).ravel()
    feat["t2m_anom_ete"] = (ete - ete[:, base_idx].mean(axis=1, keepdims=True)).ravel()

    derive_df = order.reset_index(drop=True).copy()
    for serie in derive_rows:
        derive_df[serie.name] = serie.to_numpy()

    feat = feat.sort_values(KEYS).reset_index(drop=True)
    if write:
        _write_outputs(feat, derive_df)
    return feat


def feature_columns(df: pd.DataFrame, groups: str = "A+B+C") -> list[str]:
    """Colonnes de clustering selon le jeu demandé.

    A          : les 24 valeurs mensuelles.
    A+B+C      : A, amplitudes, et tout le groupe C.
    A+C_t2m    : A et les variables C de t2m seulement (pas str, pas les amplitudes).
    latitude, longitude et year ne sont jamais inclus.
    """
    if groups not in GROUP_MODES:
        raise ValueError(f"groups doit être parmi {GROUP_MODES}, reçu {groups!r}")
    monthly = [f"{v}_{m:02d}" for v in VARS for m in range(1, 13)]
    if groups == "A":
        cols = monthly
    elif groups == "A+C_t2m":
        cols = monthly + [
            "t2m_anom", "t2m_anom_mm3", "t2m_delta_an", "t2m_pente_cum",
            "t2m_anom_hiver", "t2m_anom_ete",
        ]
    else:
        cols = monthly + [
            "t2m_amplitude", "str_amplitude",
            "t2m_anom", "str_anom",
            "t2m_anom_mm3", "str_anom_mm3",
            "t2m_delta_an", "str_delta_an",
            "t2m_pente_cum", "str_pente_cum",
            "t2m_anom_hiver", "t2m_anom_ete",
        ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes du profil : {missing}")
    return cols


def _dictionary() -> pd.DataFrame:
    rows = []
    for var, unit in (("t2m", "°C"), ("str", "W m-2")):
        for m in range(1, 13):
            rows.append({
                "nom": f"{var}_{m:02d}",
                "formule": f"{var} du mois {m:02d} de l'année",
                "unite": unit,
                "groupe": "A",
                "sens": "Profil mensuel de l'année. Pas de latitude, longitude ni year.",
            })
        rows.append({
            "nom": f"{var}_amplitude",
            "formule": f"max({var}_01..{var}_12) - min({var}_01..{var}_12)",
            "unite": unit,
            "groupe": "B",
            "sens": "Contraste saisonnier intra-annuel.",
        })
        rows.append({
            "nom": f"{var}_anom",
            "formule": f"moyenne({var}_01..12) - normale du point (moyenne des moyennes annuelles {BASELINE[0]}-{BASELINE[-1]})",
            "unite": unit,
            "groupe": "C",
            "sens": "Écart de l'année à la normale locale 2015-2019.",
        })
        rows.append({
            "nom": f"{var}_anom_mm3",
            "formule": "moyenne de anom sur la fenêtre de 3 ans finissant à l'année courante (1 an en 2015, 2 ans en 2016)",
            "unite": unit,
            "groupe": "C",
            "sens": "Signal d'anomalie lissé, aligné en fin de fenêtre.",
        })
        rows.append({
            "nom": f"{var}_delta_an",
            "formule": "moyenne annuelle(Y) - moyenne annuelle(Y-1) ; 0 en 2015 (pas d'année précédente)",
            "unite": unit,
            "groupe": "C",
            "sens": "Le 0 de 2015 est une convention, pas une stagnation mesurée.",
        })
        rows.append({
            "nom": f"{var}_pente_cum",
            "formule": f"pente OLS des moyennes annuelles du point de {YEAR_MIN} à l'année courante ; 0 en 2015 et 2016",
            "unite": f"{unit}/an",
            "groupe": "C",
            "sens": "Une ou deux années ne donnent pas une pente stable : 2015 et 2016 sont fixées à 0.",
        })
    rows.append({
        "nom": "t2m_anom_hiver",
        "formule": "moyenne(t2m_12, t2m_01, t2m_02) - normale hiver du point (2015-2019)",
        "unite": "°C",
        "groupe": "C",
        "sens": "Hiver = mois 12, 1 et 2 de la même année civile (décembre 2014 n'est pas dans le jeu).",
    })
    rows.append({
        "nom": "t2m_anom_ete",
        "formule": "moyenne(t2m_06, t2m_07, t2m_08) - normale été du point (2015-2019)",
        "unite": "°C",
        "groupe": "C",
        "sens": "Écart de l'été (juin-août) à la normale d'été 2015-2019.",
    })
    rows.append({
        "nom": "t2m_derive",
        "formule": f"pente OLS des moyennes annuelles t2m de {YEAR_MIN} à {YEAR_MAX} (constante par point)",
        "unite": "°C/an",
        "groupe": "hors clustering",
        "sens": "Fichier derive_long_terme.parquet, utile pour une carte. Absente du jeu de clustering.",
    })
    rows.append({
        "nom": "str_derive",
        "formule": f"pente OLS des moyennes annuelles str de {YEAR_MIN} à {YEAR_MAX} (constante par point)",
        "unite": "W m-2/an",
        "groupe": "hors clustering",
        "sens": "Fichier derive_long_terme.parquet. Absente du jeu de clustering.",
    })
    return pd.DataFrame(rows)


def _controls(feat: pd.DataFrame) -> pd.DataFrame:
    cols = feature_columns(feat, "A+B+C")
    sizes = feat.groupby("year").size()
    points = [set(map(tuple, g[["latitude", "longitude"]].to_numpy()))
              for _, g in feat.groupby("year")]
    same = all(p == points[0] for p in points)
    std = feat[cols].std(ddof=0)
    dead = std[std == 0].index.tolist()
    return pd.DataFrame([{
        "nb_lignes": int(len(feat)),
        "nb_points": int(feat.groupby(["latitude", "longitude"]).ngroups),
        "nb_annees": int(feat["year"].nunique()),
        "annees": f"{int(feat['year'].min())}-{int(feat['year'].max())}",
        "nb_nan": int(feat[cols].isna().sum().sum()),
        "nb_doublons_point_annee": int(feat.duplicated(KEYS).sum()),
        "meme_ensemble_de_points": bool(same and sizes.nunique() == 1),
        "lignes_par_annee": int(sizes.iloc[0]),
        "nb_features_A": len(feature_columns(feat, "A")),
        "nb_features_ABC": len(cols),
        "nb_features_A_Ct2m": len(feature_columns(feat, "A+C_t2m")),
        "features_ecart_type_nul": ",".join(dead),
        "annee_exclue_incomplete": 2026,
    }])


def _write_outputs(feat: pd.DataFrame, derive_df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    feat.to_parquet(C.FILE_UNSUPERVISED, index=False)
    derive_df.to_parquet(FILE_DERIVE, index=False)
    dico = _dictionary()
    dico.to_csv(C.TABLES / "03_dictionnaire_variables.csv", index=False)
    ctrl = _controls(feat)
    ctrl.to_csv(C.TABLES / "03_controles_dataset.csv", index=False)

    str_cols = [f"str_{m:02d}" for m in range(1, 13)]
    feat = feat.copy()
    feat["_str_annuel"] = feat[str_cols].mean(axis=1)
    by_year = feat.groupby("year", as_index=False).agg(
        str_moyenne_annuelle=("_str_annuel", "mean"),
        str_anom_moyenne=("str_anom", "mean"),
        t2m_anom_moyenne=("t2m_anom", "mean"),
    )
    by_year.to_csv(C.TABLES / "03_str_serie_annuelle.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(by_year["year"], by_year["t2m_anom_moyenne"], marker="o", label="t2m_anom")
    ax.plot(by_year["year"], by_year["str_anom_moyenne"], marker="o", label="str_anom")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Année")
    ax.set_ylabel("Anomalie moyenne spatiale")
    ax.set_title("Anomalie moyenne par année (normale 2015-2019)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_anomalie_moyenne_par_annee.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    axes[0].plot(by_year["year"], by_year["str_moyenne_annuelle"], marker="o", color="C0")
    axes[0].axvspan(2022, 2024, color="orange", alpha=0.2, label="2022-2024")
    axes[0].set_title("Moyenne spatiale de str (W m-2)")
    axes[0].set_xlabel("Année")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(by_year["year"], by_year["str_anom_moyenne"], marker="o", color="C1")
    axes[1].axvspan(2022, 2024, color="orange", alpha=0.2)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_title("Moyenne spatiale de str_anom")
    axes[1].set_xlabel("Année")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_str_controle_ecmwf.png", dpi=160)
    plt.close(fig)

    y2025 = feat[feat["year"] == YEAR_MAX]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, col, title in (
        (axes[0], "t2m_pente_cum", "t2m_pente_cum 2025 (°C/an)"),
        (axes[1], "str_pente_cum", "str_pente_cum 2025 (W m-2/an)"),
    ):
        sc = ax.scatter(y2025["longitude"], y2025["latitude"], c=y2025[col],
                        s=6, cmap="coolwarm")
        fig.colorbar(sc, ax=ax, fraction=0.046)
        ax.set_title(title)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_carte_pente_cum_2025.png", dpi=160)
    plt.close(fig)

    ccols = [r["nom"] for _, r in _dictionary().iterrows() if r["groupe"] == "C"]
    corr = feat[ccols].corr()
    corr.to_csv(C.TABLES / "03_correlation_groupe_C.csv")
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ccols)), ccols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(ccols)), ccols, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Corrélation des variables du groupe C")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_correlation_groupe_C.png", dpi=160)
    plt.close(fig)

    print(f"écrit : {C.FILE_UNSUPERVISED}  {feat.shape}", flush=True)
    print(ctrl.to_string(index=False), flush=True)


# --------------------------------------------------------------------------
# AutoEncoder (PyTorch si disponible, sinon MLPRegressor sklearn)
# --------------------------------------------------------------------------
def autoencoder_embedding(
    X: np.ndarray,
    bottleneck: int = C.AE_BOTTLENECK,
    seed: int = C.RANDOM_STATE,
    return_info: bool = False,
):
    """Auto-encodeur symétrique à goulot d'étranglement.

    Utilise PyTorch (CPU) si installé, sinon repli sur MLPRegressor sklearn.
    """
    try:
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        np.random.seed(seed)
        n_in = X.shape[1]
        X_t = torch.tensor(X, dtype=torch.float32)

        encoder = nn.Sequential(
            nn.Linear(n_in, 32),
            nn.ReLU(),
            nn.Linear(32, bottleneck),
        )
        decoder = nn.Sequential(
            nn.ReLU(),
            nn.Linear(bottleneck, 32),
            nn.ReLU(),
            nn.Linear(32, n_in),
        )
        model = nn.Sequential(encoder, decoder)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        ds = torch.utils.data.TensorDataset(X_t)
        loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)

        best_loss = float("inf")
        patience, wait = 12, 0
        for _ in range(120):
            model.train()
            epoch_loss = 0.0
            for (batch,) in loader:
                opt.zero_grad()
                recon = model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item()) * len(batch)
            epoch_loss /= len(X_t)
            if epoch_loss < best_loss - 1e-5:
                best_loss = epoch_loss
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        model.eval()
        with torch.no_grad():
            Z = encoder(X_t).numpy()
            recon_all = model(X_t)
            mse = float(loss_fn(recon_all, X_t).item())
        backend = "pytorch"
    except ImportError:
        from sklearn.neural_network import MLPRegressor

        ae = MLPRegressor(
            hidden_layer_sizes=(32, bottleneck, 32),
            activation="relu", solver="adam", learning_rate_init=1e-3,
            max_iter=400, early_stopping=True, n_iter_no_change=15,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ae.fit(X, X)
        h = X
        for i in range(2):
            h = h @ ae.coefs_[i] + ae.intercepts_[i]
            h = np.maximum(h, 0)
        Z = h
        mse = float(np.mean((X - ae.predict(X)) ** 2))
        backend = "sklearn_mlp"

    if return_info:
        return Z, {"mse_reconstruction": mse, "bottleneck": int(bottleneck), "backend": backend}
    return Z


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------
def k_distances(X: np.ndarray, min_samples: int) -> np.ndarray:
    """Distances triées au k-ième voisin — la courbe dont on cherche le coude."""
    from sklearn.neighbors import NearestNeighbors

    d, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(d[:, -1])


def _dbscan_space(X: np.ndarray) -> np.ndarray:
    """DBSCAN raisonne sur des densités : on réduit d'abord la dimension (ACP 95 %)."""
    from sklearn.decomposition import PCA

    return PCA(n_components=0.95, random_state=C.RANDOM_STATE).fit_transform(X)


def fit_dbscan(Z: np.ndarray, min_samples: int = C.DBSCAN_MIN_SAMPLES,
               max_noise: float = C.DBSCAN_MAX_NOISE):
    """Choisit eps sur la courbe des k-distances puis renvoie (labels, eps).

    Le coude seul donne un eps trop petit dès que le nuage est un continuum :
    on balaie donc les centiles de la courbe et on retient le eps qui maximise
    la silhouette sous contrainte de bruit. Repli, dans l'ordre : le eps le
    moins bruité parmi ceux donnant au moins deux groupes, puis le eps médian
    — auquel cas DBSCAN ne voit qu'une seule classe de densité, ce qui est un
    résultat en soi et doit être rapporté tel quel.
    """
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import silhouette_score

    y = k_distances(Z, min_samples)
    runs = []
    for p in range(5, 100, 5):
        eps = float(np.percentile(y, p))
        if eps <= 0:
            continue
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
        keep = lab >= 0
        runs.append({"eps": eps, "labels": lab,
                     "k": len(np.unique(lab[keep])), "bruit": float((~keep).mean())})

    multi = [r for r in runs if r["k"] >= 2]
    sous_seuil = [r for r in multi if r["bruit"] <= max_noise]
    if sous_seuil:
        best = max(sous_seuil,
                   key=lambda r: silhouette_score(Z[r["labels"] >= 0],
                                                  r["labels"][r["labels"] >= 0]))
    elif multi:
        best = min(multi, key=lambda r: r["bruit"])
    else:
        best = runs[len(runs) // 2]
    return best["labels"], best["eps"]


def _canonical(labels: np.ndarray, order_by: np.ndarray) -> np.ndarray:
    """Renumérote les clusters par `order_by` croissant (bruit DBSCAN laissé à -1).

    Sans cela les étiquettes sont arbitraires et incomparables d'une année à l'autre.
    """
    valid = labels >= 0
    uniq = np.unique(labels[valid])
    means = {c: order_by[valid & (labels == c)].mean() for c in uniq}
    rank = {c: i for i, c in enumerate(sorted(uniq, key=means.get))}
    return np.array([rank.get(l, -1) for l in labels])


def cluster_one_year(X: np.ndarray, order_by: np.ndarray, k: int = C.N_CLUSTERS) -> dict:
    from sklearn.cluster import AgglomerativeClustering, KMeans

    def dbscan():
        return fit_dbscan(_dbscan_space(X))[0]

    algos = {
        "kmeans": lambda: KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(X),
        "agnes": lambda: AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X),
        "dbscan": dbscan,
        "ae_kmeans": lambda: KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE)
                             .fit_predict(autoencoder_embedding(X)),
    }
    return {name: _canonical(fn(), order_by) for name, fn in algos.items()}


def score(X: np.ndarray, labels: np.ndarray) -> dict:
    from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                                 silhouette_score)

    mask = labels >= 0
    n_clusters = len(np.unique(labels[mask]))
    out = {"n_clusters": n_clusters, "bruit": float((~mask).mean())}
    if n_clusters < 2 or mask.sum() < 3:
        return {**out, "silhouette": np.nan, "calinski": np.nan, "davies_bouldin": np.nan}
    return {
        **out,
        "silhouette": silhouette_score(X[mask], labels[mask]),
        "calinski": calinski_harabasz_score(X[mask], labels[mask]),
        "davies_bouldin": davies_bouldin_score(X[mask], labels[mask]),
    }


def run_all_years(profiles: pd.DataFrame | None = None, k: int = C.N_CLUSTERS):
    """Clustering année par année. Renvoie (étiquettes, tableau de scores)."""
    from sklearn.preprocessing import StandardScaler

    if profiles is None:
        profiles = pd.read_parquet(C.FILE_UNSUPERVISED)

    cols = feature_columns(profiles)
    # Standardisation globale (et non par année) : les clusters restent
    # comparables d'une année à l'autre, ce qu'exige l'analyse d'évolution.
    scaled = pd.DataFrame(StandardScaler().fit_transform(profiles[cols]),
                          columns=cols, index=profiles.index)

    labels, scores = [], []
    for year, idx in profiles.groupby("year").groups.items():
        X = scaled.loc[idx].to_numpy()
        month_cols = [f"t2m_{m:02d}" for m in range(1, 13)]
        order_by = profiles.loc[idx, month_cols].mean(axis=1).to_numpy()
        res = cluster_one_year(X, order_by, k=k)

        frame = profiles.loc[idx, KEYS].copy()
        for algo, lab in res.items():
            frame[algo] = lab
            scores.append({"year": int(year), "algo": algo, **score(X, lab)})
        labels.append(frame)
        print(f"  {year} : " + "  ".join(
            f"{a}={len(np.unique(l[l >= 0]))}cl" for a, l in res.items()))

    labels = pd.concat(labels, ignore_index=True)
    labels.to_parquet(C.FILE_CLUSTERS, index=False)
    return labels, pd.DataFrame(scores)


# --------------------------------------------------------------------------
# Évolution sur la décennie
# --------------------------------------------------------------------------
def evolution(labels: pd.DataFrame, profiles: pd.DataFrame, algo: str = "kmeans"):
    """Effectif et température moyenne de chaque cluster, année par année."""
    month_t = [f"t2m_{m:02d}" for m in range(1, 13)]
    month_s = [f"str_{m:02d}" for m in range(1, 13)]
    extra = profiles[KEYS].copy()
    extra["t2m_annuel"] = profiles[month_t].mean(axis=1)
    extra["str_annuel"] = profiles[month_s].mean(axis=1)
    extra["t2m_anom"] = profiles["t2m_anom"]
    merged = labels.merge(extra, on=KEYS)
    tab = (
        merged[merged[algo] >= 0]
        .groupby(["year", algo])
        .agg(effectif=("t2m_annuel", "size"),
             t2m_moyen=("t2m_annuel", "mean"),
             anomalie=("t2m_anom", "mean"),
             str_moyen=("str_annuel", "mean"))
        .reset_index()
        .rename(columns={algo: "cluster"})
    )
    tab["part"] = tab["effectif"] / tab.groupby("year")["effectif"].transform("sum")
    return tab


def transitions(labels: pd.DataFrame, algo: str = "kmeans") -> pd.DataFrame:
    """Matrice de transition des points entre la première et la dernière année."""
    y0, y1 = labels["year"].min(), labels["year"].max()
    a = labels[labels["year"] == y0].set_index(["latitude", "longitude"])[algo]
    b = labels[labels["year"] == y1].set_index(["latitude", "longitude"])[algo]
    joined = pd.concat([a.rename(str(y0)), b.rename(str(y1))], axis=1).dropna()
    return pd.crosstab(joined[str(y0)], joined[str(y1)], normalize="index").round(3)


def detect_elbow_chord(ks: list[int], inertias: list[float]) -> int:
    """Détection reproductible du coude par la méthode de la corde (distance max à la droite)."""
    x = np.asarray(ks, dtype=float)
    y = np.asarray(inertias, dtype=float)
    # Normalisation [0, 1] pour que les échelles x et y soient comparables
    xn = (x - x[0]) / max(x[-1] - x[0], 1e-12)
    yn = (y - y[-1]) / max(y[0] - y[-1], 1e-12)
    p1 = np.array([xn[0], yn[0]])
    p2 = np.array([xn[-1], yn[-1]])
    v = p2 - p1
    v_norm = np.linalg.norm(v)
    dists = [abs(np.cross(v, np.array([xn[i], yn[i]]) - p1)) / v_norm for i in range(len(ks))]
    return int(ks[int(np.argmax(dists))])


def evaluate_k_range(
    profiles: pd.DataFrame | None = None,
    ks=range(2, 9),
    groups: str = "A+B+C",
    n_seeds: int = 10,
) -> pd.DataFrame:
    """Phase 2 : évalue k=2..8 par année ET sur l'ensemble, avec stabilité ARI (10 graines)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )
    from sklearn.preprocessing import StandardScaler

    if profiles is None:
        profiles = pd.read_parquet(C.FILE_UNSUPERVISED)

    cols = feature_columns(profiles, groups)
    X_all = StandardScaler().fit_transform(profiles[cols])
    ks_list = list(ks)
    seeds = [C.RANDOM_STATE + i for i in range(n_seeds)]

    def _eval_block(portee: str, X_blk: np.ndarray, sil_sample: int | None = None) -> list[dict]:
        inertias = []
        tmp = []
        for k in ks_list:
            km0 = KMeans(n_clusters=k, n_init=10, random_state=seeds[0]).fit(X_blk)
            labels_list = [km0.labels_] + [
                KMeans(n_clusters=k, n_init=3, random_state=s).fit_predict(X_blk)
                for s in seeds[1:]
            ]
            aris = [
                adjusted_rand_score(labels_list[i], labels_list[j])
                for i in range(n_seeds)
                for j in range(i + 1, n_seeds)
            ]
            inertias.append(float(km0.inertia_))
            sil = silhouette_score(
                X_blk, km0.labels_,
                sample_size=sil_sample,
                random_state=C.RANDOM_STATE if sil_sample else None,
            )
            tmp.append({
                "portee": portee,
                "k": int(k),
                "inertie": float(km0.inertia_),
                "silhouette": float(sil),
                "davies_bouldin": float(davies_bouldin_score(X_blk, km0.labels_)),
                "calinski_harabasz": float(calinski_harabasz_score(X_blk, km0.labels_)),
                "ari_stabilite": float(np.mean(aris)),
            })
        coude = detect_elbow_chord(ks_list, inertias)
        for r in tmp:
            r["est_coude_corde"] = bool(r["k"] == coude)
        return tmp

    rows = []
    for year, idx in profiles.groupby("year").groups.items():
        rows.extend(_eval_block(str(int(year)), X_all[idx]))
    rows.extend(_eval_block("ensemble", X_all, sil_sample=15000))
    return pd.DataFrame(rows)


def agnes_linkage_comparison(X: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Compare single/complete/average/ward par corrélation cophénétique et renvoie (table, Z_ward)."""
    from scipy.cluster.hierarchy import cophenet, linkage
    from scipy.spatial.distance import pdist

    d_cond = pdist(X, metric="euclidean")
    rows = []
    Z_ward = None
    for method in ("ward", "average", "complete", "single"):
        Z = linkage(X, method=method)
        coph, _ = cophenet(Z, d_cond)
        rows.append({"linkage": method, "correlation_cophenetique": float(coph)})
        if method == "ward":
            Z_ward = Z
    return pd.DataFrame(rows), Z_ward


def run_phase3_and_4(
    profiles: pd.DataFrame | None = None,
    k: int = C.N_CLUSTERS,
    groups: str = "A+B+C",
) -> dict:
    """Exécute les 4 algorithmes année par année, calcule les scores (espace commun + propre) et diagnostics."""
    import time
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    if profiles is None:
        profiles = pd.read_parquet(C.FILE_UNSUPERVISED)

    cols = feature_columns(profiles, groups)
    X_all = StandardScaler().fit_transform(profiles[cols])
    month_cols = [f"t2m_{m:02d}" for m in range(1, 13)]

    labels_frames = []
    scores_rows = []
    dbscan_rows = []
    ae_rows = []
    stability_rows = []
    timings = {"kmeans": 0.0, "agnes": 0.0, "dbscan": 0.0, "ae_kmeans": 0.0}

    ref_year = YEAR_MIN
    centroids_by_year = {a: {} for a in ("kmeans", "agnes", "ae_kmeans")}
    embeddings_cache = {}

    for year, idx in profiles.groupby("year").groups.items():
        y_int = int(year)
        X = X_all[idx]
        order_by = profiles.loc[idx, month_cols].mean(axis=1).to_numpy()

        # 1. K-Means
        t0 = time.perf_counter()
        lab_km = _canonical(
            KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(X),
            order_by,
        )
        timings["kmeans"] += time.perf_counter() - t0
        # Stabilité K-Means (5 graines)
        km_seeds = [
            KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE + s).fit_predict(X)
            for s in range(5)
        ]
        ari_km = float(np.mean([
            adjusted_rand_score(km_seeds[i], km_seeds[j])
            for i in range(5) for j in range(i + 1, 5)
        ]))
        stability_rows.append({"year": y_int, "algo": "kmeans", "ari_graines": ari_km})

        # 2. AGNES (Ward, déterministe)
        t0 = time.perf_counter()
        lab_ag = _canonical(
            AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X),
            order_by,
        )
        timings["agnes"] += time.perf_counter() - t0
        stability_rows.append({"year": y_int, "algo": "agnes", "ari_graines": 1.0})

        # 3. DBSCAN (sur ACP 95 %)
        t0 = time.perf_counter()
        pca = PCA(n_components=0.95, random_state=C.RANDOM_STATE)
        Z_pca = pca.fit_transform(X)
        raw_db, eps_db = fit_dbscan(Z_pca, min_samples=C.DBSCAN_MIN_SAMPLES, max_noise=C.DBSCAN_MAX_NOISE)
        lab_db = _canonical(raw_db, order_by)
        timings["dbscan"] += time.perf_counter() - t0
        n_cl_db = int(len(np.unique(lab_db[lab_db >= 0])))
        noise_db = float((lab_db < 0).mean())
        dbscan_rows.append({
            "year": y_int,
            "pca_n_components": int(pca.n_components_),
            "variance_expliquee_pca": float(pca.explained_variance_ratio_.sum()),
            "min_samples": int(C.DBSCAN_MIN_SAMPLES),
            "eps": float(eps_db),
            "n_clusters": n_cl_db,
            "bruit": noise_db,
            "couverture": 1.0 - noise_db,
            "critere": "max silhouette avec bruit <= 0.20 (sinon min bruit)",
        })
        stability_rows.append({"year": y_int, "algo": "dbscan", "ari_graines": 1.0})

        # 4. AutoEncoder + K-Means
        t0 = time.perf_counter()
        Z_ae, ae_info = autoencoder_embedding(X, bottleneck=C.AE_BOTTLENECK, seed=C.RANDOM_STATE, return_info=True)
        lab_ae = _canonical(
            KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(Z_ae),
            order_by,
        )
        timings["ae_kmeans"] += time.perf_counter() - t0
        # Stabilité AE-KMeans sur 3 graines
        ae_labs = [lab_ae]
        for s in (1, 2):
            Z_s = autoencoder_embedding(X, bottleneck=C.AE_BOTTLENECK, seed=C.RANDOM_STATE + s)
            ae_labs.append(KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE + s).fit_predict(Z_s))
        ari_ae = float(np.mean([
            adjusted_rand_score(ae_labs[i], ae_labs[j])
            for i in range(3) for j in range(i + 1, 3)
        ]))
        ae_rows.append({"year": y_int, **ae_info, "ari_stabilite_graines": ari_ae})
        stability_rows.append({"year": y_int, "algo": "ae_kmeans", "ari_graines": ari_ae})

        if y_int == 2020:
            embeddings_cache["X_2020"] = X
            embeddings_cache["Z_pca_2020"] = Z_pca
            embeddings_cache["eps_2020"] = eps_db

        res = {"kmeans": lab_km, "agnes": lab_ag, "dbscan": lab_db, "ae_kmeans": lab_ae}
        frame = profiles.loc[idx, KEYS].copy()
        for algo, lab in res.items():
            frame[algo] = lab
            # Évaluation dans l'espace commun 36D
            sc_comm = score(X, lab)
            scores_rows.append({
                "year": y_int,
                "algo": algo,
                "espace": "commun_36D",
                "couverture": 1.0 - sc_comm["bruit"],
                **sc_comm,
                "note": "eps choisi via silhouette (optimiste)" if algo == "dbscan" else "",
            })
            if algo in centroids_by_year:
                centroids_by_year[algo][y_int] = np.vstack([
                    X[lab == c].mean(axis=0) for c in range(k)
                ])
        # Évaluation dans l'espace propre (DBSCAN -> ACP, AE-KMeans -> goulot AE)
        sc_db_own = score(Z_pca, lab_db)
        scores_rows.append({
            "year": y_int, "algo": "dbscan", "espace": "propre_ACP",
            "couverture": 1.0 - sc_db_own["bruit"], **sc_db_own,
            "note": "eps choisi via silhouette (optimiste)",
        })
        sc_ae_own = score(Z_ae, lab_ae)
        scores_rows.append({
            "year": y_int, "algo": "ae_kmeans", "espace": "propre_AE",
            "couverture": 1.0 - sc_ae_own["bruit"], **sc_ae_own,
            "note": "",
        })

        labels_frames.append(frame)
        print(f"  {y_int} : " + "  ".join(f"{a}={len(np.unique(l[l >= 0]))}cl" for a, l in res.items()), flush=True)

    labels_df = pd.concat(labels_frames, ignore_index=True)
    labels_df.to_parquet(C.FILE_CLUSTERS, index=False)

    # Cohérence inter-années des centroïdes par rapport à 2015
    coherence_rows = []
    for algo, by_y in centroids_by_year.items():
        c_ref = by_y[ref_year]
        for y_int, c_y in sorted(by_y.items()):
            # Distance euclidienne entre chaque centroïde de l'année et ceux de 2015
            dists = np.linalg.norm(c_y[:, None, :] - c_ref[None, :, :], axis=2)
            matched = np.argmin(dists, axis=1)
            mean_diag_dist = float(np.mean(np.diag(dists)))
            coherence_rows.append({
                "algo": algo,
                "year": y_int,
                "ref_year": ref_year,
                "correspondance_exacte": bool(np.array_equal(matched, np.arange(k))),
                "distance_moyenne_centroides": mean_diag_dist,
            })

    return {
        "labels": labels_df,
        "scores": pd.DataFrame(scores_rows),
        "dbscan": pd.DataFrame(dbscan_rows),
        "ae": pd.DataFrame(ae_rows),
        "stability": pd.DataFrame(stability_rows),
        "coherence": pd.DataFrame(coherence_rows),
        "timings": timings,
        "cache_2020": embeddings_cache,
    }


def run_ablation_groups(profiles: pd.DataFrame | None = None, k: int = C.N_CLUSTERS) -> pd.DataFrame:
    """Phase 4 : compare A, A+B+C, A+C_t2m ; si ARI(A, A+B+C) > 0.95, teste pondération de C et ACP sur A."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    if profiles is None:
        profiles = pd.read_parquet(C.FILE_UNSUPERVISED)

    cols_A = feature_columns(profiles, "A")
    cols_ABC = feature_columns(profiles, "A+B+C")
    cols_AC = feature_columns(profiles, "A+C_t2m")
    cols_C = [c for c in cols_ABC if c not in cols_A and not c.endswith("_amplitude")]

    X_A = StandardScaler().fit_transform(profiles[cols_A])
    X_ABC = StandardScaler().fit_transform(profiles[cols_ABC])
    X_AC = StandardScaler().fit_transform(profiles[cols_AC])

    # Variante pondérée C x3
    weights = np.array([3.0 if c in cols_C else 1.0 for c in cols_ABC])
    X_ABC_w3 = X_ABC * weights

    # Variante ACP sur A (4 composantes) + C standardisé
    X_A_pca = PCA(n_components=4, random_state=C.RANDOM_STATE).fit_transform(X_A)
    X_C_only = StandardScaler().fit_transform(profiles[cols_C])
    X_PCA_C = np.hstack([X_A_pca, X_C_only])

    variants = {
        "A": X_A,
        "A+B+C": X_ABC,
        "A+C_t2m": X_AC,
        "A+B+C_pond_C_x3": X_ABC_w3,
        "ACP4_A_plus_C": X_PCA_C,
    }

    rows = []
    for year, idx in profiles.groupby("year").groups.items():
        y_int = int(year)
        labs = {
            name: KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(X_v[idx])
            for name, X_v in variants.items()
        }
        for name, lab in labs.items():
            sc = score(variants[name][idx], lab)
            ari_vs_A = float(adjusted_rand_score(labs["A"], lab))
            rows.append({
                "year": y_int,
                "jeu_variables": name,
                "n_features": int(variants[name].shape[1]),
                "silhouette": sc["silhouette"],
                "davies_bouldin": sc["davies_bouldin"],
                "calinski": sc["calinski"],
                "ari_vs_A": ari_vs_A,
            })

    df_ab = pd.DataFrame(rows)
    return df_ab


def run_pca_comparison(
    profiles: pd.DataFrame | None = None,
    k: int = C.N_CLUSTERS,
    groups: str = "A+B+C",
    pca_variance: float = 0.95,
) -> pd.DataFrame:
    """Compare K-Means et AGNES (Ward) sans PCA (36D) vs avec PCA (variance retenue)."""
    import time
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    if profiles is None:
        profiles = pd.read_parquet(C.FILE_UNSUPERVISED)

    cols = feature_columns(profiles, groups)
    X_all = StandardScaler().fit_transform(profiles[cols])
    n_orig = X_all.shape[1]

    rows = []
    for year, idx in profiles.groupby("year").groups.items():
        y_int = int(year)
        X = X_all[idx]

        pca = PCA(n_components=pca_variance, random_state=C.RANDOM_STATE)
        Z = pca.fit_transform(X)
        n_pca = int(pca.n_components_)
        var_exp = float(pca.explained_variance_ratio_.sum())

        # 1. K-Means sans PCA vs avec PCA
        t0 = time.perf_counter()
        km_raw = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
        t_km_raw = time.perf_counter() - t0

        t0 = time.perf_counter()
        km_pca = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Z)
        t_km_pca = time.perf_counter() - t0

        ari_km = float(adjusted_rand_score(km_raw.labels_, km_pca.labels_))

        # 2. AGNES (Ward) sans PCA vs avec PCA
        t0 = time.perf_counter()
        ag_raw = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        t_ag_raw = time.perf_counter() - t0

        t0 = time.perf_counter()
        ag_pca = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
        t_ag_pca = time.perf_counter() - t0

        ari_ag = float(adjusted_rand_score(ag_raw, ag_pca))

        configs = [
            ("kmeans", "sans_PCA_36D", km_raw.labels_, X, n_orig, 1.0, float(km_raw.inertia_), 1.0, t_km_raw),
            ("kmeans", "avec_PCA_eval_PCA", km_pca.labels_, Z, n_pca, var_exp, float(km_pca.inertia_), ari_km, t_km_pca),
            ("kmeans", "avec_PCA_eval_36D", km_pca.labels_, X, n_pca, var_exp, np.nan, ari_km, t_km_pca),
            ("agnes", "sans_PCA_36D", ag_raw, X, n_orig, 1.0, np.nan, 1.0, t_ag_raw),
            ("agnes", "avec_PCA_eval_PCA", ag_pca, Z, n_pca, var_exp, np.nan, ari_ag, t_ag_pca),
            ("agnes", "avec_PCA_eval_36D", ag_pca, X, n_pca, var_exp, np.nan, ari_ag, t_ag_pca),
        ]
        for algo, variante, lab, space, ndim, vexp, inertie, ari_ref, dt in configs:
            sc = score(space, lab)
            rows.append({
                "year": y_int,
                "algo": algo,
                "variante": variante,
                "n_dims": ndim,
                "variance_expliquee": vexp,
                "inertie": inertie,
                "silhouette": sc["silhouette"],
                "davies_bouldin": sc["davies_bouldin"],
                "calinski": sc["calinski"],
                "ari_vs_sans_pca": ari_ref,
                "temps_s": dt,
            })

    return pd.DataFrame(rows)


def consecutive_transitions_and_ari(labels: pd.DataFrame, algo: str = "kmeans") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phase 5 : stabilité ARI et part de changement entre années consécutives t -> t+1."""
    from sklearn.metrics import adjusted_rand_score

    years = sorted(labels["year"].unique())
    stab_rows = []
    trans_rows = []
    for y0, y1 in zip(years[:-1], years[1:]):
        a = labels[labels["year"] == y0].set_index(["latitude", "longitude"])[algo]
        b = labels[labels["year"] == y1].set_index(["latitude", "longitude"])[algo]
        joined = pd.concat([a.rename("prev"), b.rename("next")], axis=1).dropna()
        valid = joined[(joined["prev"] >= 0) & (joined["next"] >= 0)]
        pct_change = float((valid["prev"] != valid["next"]).mean())
        ari = float(adjusted_rand_score(valid["prev"], valid["next"]))
        stab_rows.append({
            "annee_t": int(y0),
            "annee_t1": int(y1),
            "part_changement": pct_change,
            "ari_consecutif": ari,
        })
        ct = pd.crosstab(valid["prev"], valid["next"], normalize="index").round(4)
        for c_from in ct.index:
            row = {"annee_t": int(y0), "annee_t1": int(y1), "cluster_t": int(c_from)}
            for c_to in ct.columns:
                row[f"vers_{int(c_to)}"] = float(ct.loc[c_from, c_to])
            trans_rows.append(row)
    return pd.DataFrame(stab_rows), pd.DataFrame(trans_rows)


def migration_indicators(
    evo_df: pd.DataFrame,
    labels: pd.DataFrame,
    profiles: pd.DataFrame,
    algo: str = "kmeans",
) -> pd.DataFrame:
    """Phase 5 : pente de la part du cluster le plus chaud (avec IC 95 %), latitude frontière, flux chaud/froid."""
    from scipy.stats import linregress, t as t_dist

    c_hot = int(evo_df["cluster"].max())
    hot = evo_df[evo_df["cluster"] == c_hot].sort_values("year")
    res = linregress(hot["year"].to_numpy(dtype=float), hot["part"].to_numpy(dtype=float))
    n_y = len(hot)
    t_crit = float(t_dist.ppf(0.975, df=n_y - 2))
    ci_half = t_crit * float(res.stderr)

    y0, y1 = int(labels["year"].min()), int(labels["year"].max())
    a = labels[labels["year"] == y0].set_index(["latitude", "longitude"])[algo]
    b = labels[labels["year"] == y1].set_index(["latitude", "longitude"])[algo]
    joined = pd.concat([a.rename("c_start"), b.rename("c_end")], axis=1).dropna()
    valid = joined[(joined["c_start"] >= 0) & (joined["c_end"] >= 0)]

    part_vers_chaud = float((valid["c_end"] > valid["c_start"]).mean())
    part_vers_froid = float((valid["c_end"] < valid["c_start"]).mean())
    part_stable = float((valid["c_end"] == valid["c_start"]).mean())

    # Latitude moyenne du cluster le plus chaud et frontière Nord (percentile 95 de lat du cluster chaud)
    merged = labels.merge(profiles[KEYS], on=KEYS)
    lat_hot_y0 = float(merged[(merged["year"] == y0) & (merged[algo] == c_hot)]["latitude"].quantile(0.95))
    lat_hot_y1 = float(merged[(merged["year"] == y1) & (merged[algo] == c_hot)]["latitude"].quantile(0.95))

    return pd.DataFrame([{
        "algo": algo,
        "cluster_plus_chaud": c_hot,
        "pente_part_chaud_par_an": float(res.slope),
        "ic95_bas": float(res.slope - ci_half),
        "ic95_haut": float(res.slope + ci_half),
        "p_value_pente": float(res.pvalue),
        "r2_pente": float(res.rvalue ** 2),
        "part_vers_cluster_plus_chaud_2015_2025": part_vers_chaud,
        "part_vers_cluster_plus_froid_2015_2025": part_vers_froid,
        "part_stable_2015_2025": part_stable,
        "lat_frontiere_chaud_p95_2015": lat_hot_y0,
        "lat_frontiere_chaud_p95_2025": lat_hot_y1,
        "note": "Série courte (11 années) : interpréter la pente avec prudence.",
    }])


def elbow(profiles: pd.DataFrame | None = None, ks=range(2, 9)) -> pd.DataFrame:
    """Coude et silhouette sur l'ensemble des profils, pour fixer k."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    if profiles is None:
        profiles = pd.read_parquet(C.FILE_UNSUPERVISED)
    X = StandardScaler().fit_transform(profiles[feature_columns(profiles)])

    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertie": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    profiles = build_year_profiles()
    print("jeux de variables :",
          {g: len(feature_columns(profiles, g)) for g in GROUP_MODES})
