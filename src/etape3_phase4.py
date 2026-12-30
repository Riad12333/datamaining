"""Phase 4 : Évolution 2015-2025 (Vue 1 appariement hongrois vs Vue 2 référence fixe, A vs A+B+C)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from scipy.stats import kendalltau, theilslopes
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from . import clustering as cl
from . import config as C
from . import style as S


def _order_clusters_by_t2m(labels: np.ndarray, t2m_mean: np.ndarray) -> np.ndarray:
    """Réindexe les clusters 0..k-1 du plus froid au plus chaud selon t2m moyen."""
    unique = [c for c in np.unique(labels) if c != -1]
    means = [(c, float(t2m_mean[labels == c].mean())) for c in unique]
    means.sort(key=lambda x: x[1])
    mapping = {old: new for new, (old, _) in enumerate(means)}
    mapping[-1] = -1
    return np.array([mapping[int(l)] for l in labels], dtype=int)


def _fit_year_labels(algo: str, X_in: np.ndarray, k: int = 4, seed: int = C.RANDOM_STATE) -> np.ndarray:
    if algo == "K-Means":
        return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit_predict(X_in)
    if algo == "AGNES":
        Z = linkage(pdist(X_in, metric="euclidean"), method="ward")
        return fcluster(Z, t=k, criterion="maxclust") - 1
    if algo == "AE-KMeans":
        from . import etape3_tuning as t1
        bn = min(10, max(2, X_in.shape[1] - 1))
        Z, _ = t1.train_autoencoder_with_val(X_in, bottleneck=bn, hidden_layers=(32,), seed=seed)
        return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit_predict(Z)
    raise ValueError(f"Algorithme non supporté en Phase 4 : {algo}")


def _centroids(X: np.ndarray, labels: np.ndarray, k: int = 4) -> np.ndarray:
    return np.vstack([X[labels == c].mean(axis=0) for c in range(k)])


def _hungarian_align(X: np.ndarray, labels: np.ndarray, ref_centroids: np.ndarray, k: int = 4) -> tuple[np.ndarray, float]:
    """Aligne les labels sur ref_centroids par appariement hongrois."""
    cur_c = _centroids(X, labels, k=k)
    cost = cdist(ref_centroids, cur_c, metric="euclidean")
    r_ind, c_ind = linear_sum_assignment(cost)
    mapping = {int(c_ind[i]): int(r_ind[i]) for i in range(len(r_ind))}
    aligned = np.array([mapping[int(l)] for l in labels], dtype=int)
    mean_dist = float(cost[r_ind, c_ind].mean())
    return aligned, mean_dist


def run_phase4_evolution(chosen_algo: str = "K-Means", chosen_mode_acp: str = "sans_acp") -> dict[str, pd.DataFrame]:
    """Exécute la Phase 4 sur 2015-2025 pour A seul et A+B+C, en Vue 1 et Vue 2."""
    df = pd.read_parquet(C.FILE_UNSUPERVISED).sort_values(["year", "latitude", "longitude"]).reset_index(drop=True)
    years = sorted(df["year"].unique().tolist())
    t2m_cols = [f"t2m_{m:02d}" for m in range(1, 13)]
    str_cols = [f"str_{m:02d}" for m in range(1, 13)]
    df["_t2m_mean"] = df[t2m_cols].mean(axis=1)
    df["_str_mean"] = df[str_cols].mean(axis=1)

    pca_thresh = {"sans_acp": None, "acp_90": 0.90, "acp_95": 0.95, "acp_99": 0.99}[chosen_mode_acp]

    evo_rows = []
    trend_rows = []
    trans_rows = []
    changes_df = df[df["year"] == years[0]][["latitude", "longitude"]].reset_index(drop=True).copy()
    rob_rows = []
    maps_store: dict[tuple[str, str, int], np.ndarray] = {}

    for group_name in ("A", "A+B+C"):
        cols = cl.feature_columns(df, group_name)
        X_std = StandardScaler().fit_transform(df[cols].to_numpy(dtype=float))
        if pca_thresh is not None:
            X_in_all = PCA(n_components=pca_thresh, random_state=C.RANDOM_STATE).fit_transform(X_std)
        else:
            X_in_all = X_std

        # --- VUE 1 : clustering par année + appariement hongrois chaîné ---
        labels_v1 = np.zeros(len(df), dtype=int)
        prev_centroids = None
        for idx_y, yr in enumerate(years):
            m = (df["year"] == yr).to_numpy()
            X_y = X_in_all[m]
            raw_lab = _fit_year_labels(chosen_algo, X_y, k=4, seed=C.RANDOM_STATE)
            if idx_y == 0:
                lab_y = _order_clusters_by_t2m(raw_lab, df.loc[m, "_t2m_mean"].to_numpy())
            else:
                lab_y, _ = _hungarian_align(X_y, raw_lab, prev_centroids, k=4)
            labels_v1[m] = lab_y
            prev_centroids = _centroids(X_y, lab_y, k=4)

        # --- VUE 2 : référence fixe 2015-2019 (moyenne sur 2015-2019 -> centroïdes fixes) ---
        base_mask = df["year"].isin(range(2015, 2020)).to_numpy()
        # Profil moyen 2015-2019 par point (5351 points) pour que AGNES et K-Means soient comparables
        df_base = df.loc[base_mask, ["latitude", "longitude", "_t2m_mean"]].copy()
        df_base_idx = df.index[base_mask]
        # Moyenne des features X_in_all par point sur 2015-2019
        pts_base = df.loc[base_mask, ["latitude", "longitude"]].copy()
        pts_base["_idx"] = np.arange(len(pts_base))
        X_base_pts = (
            pd.DataFrame(X_in_all[base_mask])
            .assign(latitude=pts_base["latitude"].to_numpy(), longitude=pts_base["longitude"].to_numpy())
            .groupby(["latitude", "longitude"], sort=True)
            .mean()
            .to_numpy()
        )
        t2m_base_pts = (
            df.loc[base_mask]
            .groupby(["latitude", "longitude"], sort=True)["_t2m_mean"]
            .mean()
            .to_numpy()
        )
        raw_base = _fit_year_labels(chosen_algo, X_base_pts, k=4, seed=C.RANDOM_STATE)
        lab_base = _order_clusters_by_t2m(raw_base, t2m_base_pts)
        fixed_centroids = _centroids(X_base_pts, lab_base, k=4)
        # Affecter toutes les années 2015-2025 au centroïde fixe le plus proche
        dists_all = cdist(X_in_all, fixed_centroids, metric="euclidean")
        labels_v2 = np.argmin(dists_all, axis=1)

        # Comparaison directe Vue 1 vs Vue 2
        rob_rows.append({
            "jeu": group_name,
            "ari_vue1_vs_vue2_global": float(adjusted_rand_score(labels_v1, labels_v2)),
            "accord_exact_pct": float((labels_v1 == labels_v2).mean() * 100.0),
        })

        for vue_name, labs in (("Vue1_Hongrois", labels_v1), ("Vue2_RefFixe", labels_v2)):
            for yr in years:
                m = (df["year"] == yr).to_numpy()
                ly = labs[m]
                if yr in (2015, 2021, 2025):
                    maps_store[(group_name, vue_name, yr)] = ly
                for c in range(4):
                    mc = m & (labs == c)
                    n_c = int(mc.sum())
                    evo_rows.append({
                        "jeu": group_name,
                        "vue": vue_name,
                        "year": yr,
                        "cluster": c,
                        "n_points": n_c,
                        "part_pct": float(n_c / m.sum() * 100.0),
                        "t2m_moy": float(df.loc[mc, "_t2m_mean"].mean()) if n_c > 0 else float("nan"),
                        "str_moy": float(df.loc[mc, "_str_mean"].mean()) if n_c > 0 else float("nan"),
                    })

            # Tendances Theil-Sen & Mann-Kendall
            sub_evo = pd.DataFrame([r for r in evo_rows if r["jeu"] == group_name and r["vue"] == vue_name])
            for c in range(4):
                sc = sub_evo[sub_evo["cluster"] == c].sort_values("year")
                x_yr = sc["year"].to_numpy(dtype=float)
                y_pct = sc["part_pct"].to_numpy(dtype=float)
                ts = theilslopes(y_pct, x_yr)
                tau, pval = kendalltau(x_yr, y_pct)
                trend_rows.append({
                    "jeu": group_name,
                    "vue": vue_name,
                    "cluster": c,
                    "theil_sen_pente_pct_an": float(ts.slope),
                    "theil_sen_ic95_bas": float(ts.low_slope),
                    "theil_sen_ic95_haut": float(ts.high_slope),
                    "mann_kendall_tau": float(tau),
                    "mann_kendall_pvalue": float(pval),
                    "significatif_5pct": bool(pval < 0.05),
                })

            # Matrice de transition 2015 -> 2025
            l15 = labs[(df["year"] == 2015).to_numpy()]
            l25 = labs[(df["year"] == 2025).to_numpy()]
            for c_from in range(4):
                for c_to in range(4):
                    n_tr = int(np.sum((l15 == c_from) & (l25 == c_to)))
                    tot_from = int(np.sum(l15 == c_from))
                    trans_rows.append({
                        "jeu": group_name,
                        "vue": vue_name,
                        "de_2015": c_from,
                        "vers_2025": c_to,
                        "n_points": n_tr,
                        "part_ligne_pct": float(n_tr / tot_from * 100.0) if tot_from > 0 else 0.0,
                    })

            # Nombre de changements par point sur 2015-2025
            mat_pts = labs.reshape(len(years), -1)  # (11, 5351)
            n_chg = np.sum(mat_pts[1:, :] != mat_pts[:-1, :], axis=0)
            col_slug = f"chg_{group_name.replace('+', '')}_{vue_name}"
            changes_df[col_slug] = n_chg

    evo_df = pd.DataFrame(evo_rows)
    trend_df = pd.DataFrame(trend_rows)
    # Correction de Holm-Bonferroni sur les 16 tests de Mann-Kendall
    pvals = trend_df["mann_kendall_pvalue"].to_numpy(dtype=float)
    m_tests = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m_tests, dtype=float)
    running_max = 0.0
    for rank_i, idx_orig in enumerate(order):
        val = (m_tests - rank_i) * pvals[idx_orig]
        running_max = max(running_max, val)
        adj[idx_orig] = min(1.0, running_max)
    trend_df["mann_kendall_pvalue_holm"] = adj
    trend_df["significatif_holm_5pct"] = trend_df["mann_kendall_pvalue_holm"] < 0.05

    trans_df = pd.DataFrame(trans_rows)
    rob_df = pd.DataFrame(rob_rows)

    evo_df.to_csv(C.TABLES / "03_04_evolution_parts.csv", index=False)
    trend_df.to_csv(C.TABLES / "03_04_tendances_theilsen_mk.csv", index=False)
    trans_df.to_csv(C.TABLES / "03_04_transitions_2015_2025.csv", index=False)
    changes_df.to_csv(C.TABLES / "03_04_changements_par_point.csv", index=False)
    rob_df.to_csv(C.TABLES / "03_04_robustesse_vues.csv", index=False)

    plot_phase4_evolution(evo_df, changes_df, maps_store, chosen_algo)
    return {
        "evolution": evo_df,
        "tendances": trend_df,
        "transitions": trans_df,
        "changements": changes_df,
        "robustesse": rob_df,
    }


def plot_phase4_evolution(
    evo_df: pd.DataFrame,
    changes_df: pd.DataFrame,
    maps_store: dict,
    chosen_algo: str,
) -> None:
    S.apply_style()

    # Figure 1 : Évolution des parts (%) — A seul vs A+B+C et Vue 1 vs Vue 2
    fig, axes = plt.subplots(2, 2, figsize=(S.FIG_WIDTH_WIDE, 5.8), sharex=True, sharey=True)
    combos = [
        (axes[0, 0], "A", "Vue1_Hongrois", "Jeu A (24 var.) — Vue 1 (Hongrois)"),
        (axes[0, 1], "A", "Vue2_RefFixe", "Jeu A (24 var.) — Vue 2 (Réf. 2015–2019)"),
        (axes[1, 0], "A+B+C", "Vue1_Hongrois", "Jeu A+B+C (36 var.) — Vue 1 (Hongrois)"),
        (axes[1, 1], "A+B+C", "Vue2_RefFixe", "Jeu A+B+C (36 var.) — Vue 2 (Réf. 2015–2019)"),
    ]
    for ax, jeu, vue, title in combos:
        sub = evo_df[(evo_df["jeu"] == jeu) & (evo_df["vue"] == vue)]
        for c in range(4):
            dc = sub[sub["cluster"] == c].sort_values("year")
            ax.plot(dc["year"], dc["part_pct"], marker="o", ms=3.5, lw=1.6,
                    color=S.CLUSTER_COLORS[c], label=f"C{c} ({S.CLUSTER_NAMES[c].split('/')[0].strip()})")
        ax.axvspan(2022.5, 2024.2, color="#9E9E9E", alpha=0.15,
                   label="Période corrigée ECMWF" if (jeu == "A" and vue == "Vue1_Hongrois") else None)
        ax.set_title(title, fontsize=9.5)
        S.apply_fr_decimals(ax, x_dec=0, y_dec=0)
    axes[1, 0].set_xlabel("Année")
    axes[1, 1].set_xlabel("Année")
    axes[0, 0].set_ylabel("Part du territoire (%)")
    axes[1, 0].set_ylabel("Part du territoire (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=5, fontsize=7.5, frameon=True)
    fig.suptitle(f"Évolution des clusters ({chosen_algo}, 2015–2025)", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    S.save_fig(fig, "03_04_evolution_vues_A_vs_ABC.png", tight=False)

    # Figure 2 : Cartes 2015, 2021, 2025 (Jeu A, Vue 2) + nombre de changements (4 panneaux de même taille)
    fig, axes = plt.subplots(1, 4, figsize=(S.FIG_WIDTH_GRID + 2.2, 3.6))
    lats = changes_df["latitude"].to_numpy()
    lons = changes_df["longitude"].to_numpy()
    for ax, yr in zip(axes[:3], (2015, 2021, 2025)):
        labs = maps_store[("A", "Vue2_RefFixe", yr)]
        cols = [S.CLUSTER_COLORS[int(l)] for l in labs]
        ax.scatter(lons, lats, c=cols, s=4, marker="s", linewidths=0, zorder=2)
        S.setup_algeria_map(ax, title=f"{yr}", ylabel=(yr == 2015))
        if yr != 2015:
            ax.tick_params(axis="y", labelleft=False)

    ax = axes[3]
    chg = changes_df["chg_A_Vue2_RefFixe"].to_numpy()
    sc = ax.scatter(lons, lats, c=chg, cmap="YlOrRd", vmin=0, vmax=max(3, int(chg.max())),
                    s=4, marker="s", linewidths=0, zorder=2)
    S.setup_algeria_map(ax, title="Transitions 2015–2025", ylabel=False)
    ax.tick_params(axis="y", labelleft=False)
    cax = fig.add_axes([0.92, 0.22, 0.012, 0.56])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Nb de transitions", fontsize=8)

    # Légende clusters avec noms et t2m moyenne (Jeu A, Vue 2)
    sub_t2m = evo_df[(evo_df["jeu"] == "A") & (evo_df["vue"] == "Vue2_RefFixe")].groupby("cluster")["t2m_moy"].mean()
    handles = [
        Patch(
            facecolor=S.CLUSTER_COLORS[c],
            label=f"C{c} {S.CLUSTER_NAMES[c].split('/')[0].strip()} ({S.fmt_fr(float(sub_t2m.loc[c]), 1)} °C)",
        )
        for c in range(4)
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 0.01),
               ncol=4, fontsize=7.5, frameon=True)
    fig.suptitle(f"Cartographie des régimes ({chosen_algo}, Jeu A, Réf. fixe 2015–2019)", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.84, bottom=0.22, wspace=0.10)
    S.save_fig(fig, "03_04_cartes_clusters_2015_2025.png", tight=False)

    # Figure 3 : t2m et str moyens par cluster (Jeu A, Vue 2)
    fig, axes = plt.subplots(1, 2, figsize=(S.FIG_WIDTH_WIDE, 3.6))
    sub = evo_df[(evo_df["jeu"] == "A") & (evo_df["vue"] == "Vue2_RefFixe")]
    for c in range(4):
        dc = sub[sub["cluster"] == c].sort_values("year")
        axes[0].plot(dc["year"], dc["t2m_moy"], marker="o", ms=3.5, color=S.CLUSTER_COLORS[c], label=f"C{c}")
        axes[1].plot(dc["year"], dc["str_moy"], marker="o", ms=3.5, color=S.CLUSTER_COLORS[c], label=f"C{c}")
    axes[0].set_title("Température moyenne (t2m)")
    axes[0].set_xlabel("Année")
    axes[0].set_ylabel("t2m (°C)")
    S.apply_fr_decimals(axes[0], x_dec=0, y_dec=1)
    axes[1].set_title("Rayonnement thermique net (str)")
    axes[1].set_xlabel("Année")
    axes[1].set_ylabel("str (W m⁻²)")
    S.apply_fr_decimals(axes[1], x_dec=0, y_dec=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=8, frameon=True)
    fig.suptitle(f"Caractérisation thermique et radiative par cluster ({chosen_algo})", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    S.save_fig(fig, "03_04_profils_t2m_str_clusters.png", tight=False)
