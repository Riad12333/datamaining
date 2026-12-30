"""Phase 3 : Sélection argumentée de l'algorithme et test de robustesse."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from . import style as S

DECISION_METRICS = [
    ("silhouette", False, "Silhouette"),
    ("davies_bouldin", True, "Davies-Bouldin"),
    ("calinski_harabasz", False, "Calinski-Harabasz"),
    ("dunn", False, "Dunn"),
    ("dbcv", False, "DBCV"),
    ("ari_graines", False, "ARI graines"),
    ("ari_sous_echantillons", False, "ARI sous-éch. 80 %"),
    ("coherence_spatiale", False, "Cohérence spatiale"),
]


def run_phase3_selection(df_p2: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applique les filtres d'éligibilité, le rang moyen et le test leave-one-metric-out."""
    if df_p2 is None:
        df_p2 = pd.read_csv(C.TABLES / "03_02_comparaison_pca.csv")

    # a) Filtres d'éligibilité par (algo, mode_acp) sur 2015 et 2021
    elig_rows = []
    for (algo, mode), g in df_p2.groupby(["algo", "mode_acp"], sort=False):
        y15 = g[g["year"] == 2015].iloc[0]
        y21 = g[g["year"] == 2021].iloc[0]

        cond_k2 = (y15["n_clusters"] >= 2) and (y21["n_clusters"] >= 2)
        cond_min = (y15["plus_petit_cluster_part"] >= 0.02) and (y21["plus_petit_cluster_part"] >= 0.02)
        cond_noise = (y15["bruit"] <= 0.20) and (y21["bruit"] <= 0.20)
        cond_same_k = int(y15["n_clusters"]) == int(y21["n_clusters"])
        eligible = bool(cond_k2 and cond_min and cond_noise and cond_same_k)

        reasons = []
        if not cond_k2:
            reasons.append("n_clusters < 2")
        if not cond_min:
            reasons.append("cluster < 2 %")
        if not cond_noise:
            reasons.append("bruit > 20 %")
        if not cond_same_k:
            reasons.append(f"k diff ({int(y15['n_clusters'])} vs {int(y21['n_clusters'])})")

        mean_vals = g[[m[0] for m in DECISION_METRICS]].mean().to_dict()
        elig_rows.append({
            "algo": algo,
            "mode_acp": mode,
            "mode_acp_label": y15["mode_acp_label"],
            "n_clusters_2015": int(y15["n_clusters"]),
            "n_clusters_2021": int(y21["n_clusters"]),
            "bruit_max": float(max(y15["bruit"], y21["bruit"])),
            "min_cluster_min": float(min(y15["plus_petit_cluster_part"], y21["plus_petit_cluster_part"])),
            "eligible": eligible,
            "motif_exclusion": "; ".join(reasons) if reasons else "Éligible",
            **mean_vals,
        })

    df_elig = pd.DataFrame(elig_rows)
    sub = df_elig[df_elig["eligible"]].copy()

    # b) Rangs sur les candidats éligibles
    rank_cols = []
    for col, asc, _ in DECISION_METRICS:
        rcol = f"rang_{col}"
        sub[rcol] = sub[col].rank(ascending=asc, method="average")
        rank_cols.append(rcol)

    sub["rang_moyen"] = sub[rank_cols].mean(axis=1)
    rank_cols_no_seed = [c for c in rank_cols if c != "rang_ari_graines"]
    sub["rang_moyen_sans_ari_graines"] = sub[rank_cols_no_seed].mean(axis=1)
    sub = sub.sort_values("rang_moyen").reset_index(drop=True)
    sub["rang_final"] = np.arange(1, len(sub) + 1)
    sub["rang_final_sans_ari_graines"] = sub["rang_moyen_sans_ari_graines"].rank(ascending=True, method="min").astype(int)

    # Fusionner dans df_elig pour export complet
    df_out = df_elig.merge(
        sub[["algo", "mode_acp", "rang_moyen", "rang_final", "rang_moyen_sans_ari_graines", "rang_final_sans_ari_graines"] + rank_cols],
        on=["algo", "mode_acp"],
        how="left",
    ).sort_values(["eligible", "rang_moyen"], ascending=[False, True])
    df_out.to_csv(C.TABLES / "03_03_classement_algos.csv", index=False)

    # c) Test de robustesse : retirer une métrique à la fois
    rob_rows = []
    for drop_col, _, drop_label in DECISION_METRICS:
        kept = [f"rang_{m[0]}" for m in DECISION_METRICS if m[0] != drop_col]
        tmp = sub.copy()
        tmp["rang_moyen_loo"] = tmp[kept].mean(axis=1)
        tmp = tmp.sort_values("rang_moyen_loo")
        w1 = tmp.iloc[0]
        w2 = tmp.iloc[1] if len(tmp) > 1 else None
        rob_rows.append({
            "metrique_retiree": drop_label,
            "gagnant_algo": w1["algo"],
            "gagnant_mode_acp": w1["mode_acp"],
            "gagnant_rang_moyen": float(w1["rang_moyen_loo"]),
            "second_algo": w2["algo"] if w2 is not None else "—",
            "second_mode_acp": w2["mode_acp"] if w2 is not None else "—",
            "second_rang_moyen": float(w2["rang_moyen_loo"]) if w2 is not None else float("nan"),
        })

    df_rob = pd.DataFrame(rob_rows)
    df_rob.to_csv(C.TABLES / "03_03_robustesse_choix.csv", index=False)
    plot_phase3_selection(df_out, df_rob)
    return df_out, df_rob


def plot_phase3_selection(df_out: pd.DataFrame, df_rob: pd.DataFrame) -> None:
    S.apply_style()
    sub = df_out[df_out["eligible"]].sort_values("rang_moyen").copy()
    labels = [f"{r['algo']} ({r['mode_acp_label']})" for _, r in sub.iterrows()]
    colors = [S.ALGO_COLORS[r["algo"]] for _, r in sub.iterrows()]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(S.FIG_WIDTH_GRID + 1.0, 4.4),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.35},
    )

    # 1. Rang moyen des candidats éligibles
    ax = axes[0]
    y = np.arange(len(sub))
    ax.barh(y, sub["rang_moyen"], color=colors, height=0.62)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, float(sub["rang_moyen"].max()) + 2.2)
    ax.set_xlabel("Rang moyen (1 = meilleur sur 8 métriques)")
    ax.set_title("Classement des configurations éligibles")
    S.apply_fr_decimals(ax, x_dec=1)
    for i, (_, r) in enumerate(sub.iterrows()):
        val = float(r["rang_moyen"])
        k_txt = f"k={int(r['n_clusters_2015'])}"
        ax.text(val + 0.15, i, f"{S.fmt_fr(val, 2)} ({k_txt})", va="center", fontsize=7.0)

    # 2. Fréquence de victoire en Leave-One-Metric-Out
    ax = axes[1]
    top_counts = (
        df_rob.groupby(["gagnant_algo", "gagnant_mode_acp"], as_index=False)
        .size()
        .sort_values("size", ascending=False)
    )
    lbls_rob = [f"{r['gagnant_algo']}\n({r['gagnant_mode_acp'].replace('_', ' ')})" for _, r in top_counts.iterrows()]
    cols_rob = [S.ALGO_COLORS[r["gagnant_algo"]] for _, r in top_counts.iterrows()]
    ax.bar(np.arange(len(top_counts)), top_counts["size"], color=cols_rob, width=0.5)
    ax.set_xticks(np.arange(len(top_counts)), lbls_rob, fontsize=8)
    ax.set_ylim(0, 9)
    ax.set_ylabel("Victoires (sur 8 retraits)")
    ax.set_title("Sensibilité au retrait d'une métrique")
    S.apply_fr_decimals(ax, y_dec=0)
    for i, val in enumerate(top_counts["size"]):
        ax.text(i, val + 0.2, f"{int(val)}/8", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle("Choix de l'algorithme et sensibilité aux métriques")
    S.save_fig(fig, "03_03_choix_algorithme.png", tight=False)
