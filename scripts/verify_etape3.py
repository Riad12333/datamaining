"""Vérification totale de l'Étape 3 (Phase 7).

Échoue avec un message clair (exit code 1) si :
1. NaN, doublons, ou points différents d'une année à l'autre ;
2. latitude, longitude ou year dans les entrées ;
3. un goulot >= dimension d'entrée ;
4. un chiffre clé d'un fichier .md ne correspond pas au CSV source ;
5. une figure listée dans reports/INDEX.md est absente ;
6. deux exécutions avec la même graine donnent des étiquettes différentes.
"""

from __future__ import annotations

import pathlib
import re
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import clustering as cl
from src import config as C
from src import etape3_tuning as t1


def fail(msg: str) -> None:
    print(f"[ECHEC] {msg}", file=sys.stderr)
    sys.exit(1)


def check_dataset_integrity() -> tuple[pd.DataFrame, np.ndarray]:
    df, X_all, cols = t1.load_standardized_abc()
    if df[cols].isna().any().any():
        fail(f"NaN détectés dans unsupervised.parquet : {int(df[cols].isna().sum().sum())}")
    dups = int(df.duplicated(["latitude", "longitude", "year"]).sum())
    if dups > 0:
        fail(f"Doublons (latitude, longitude, year) détectés : {dups}")

    pts_by_year = [
        set(map(tuple, g[["latitude", "longitude"]].to_numpy()))
        for _, g in df.groupby("year")
    ]
    if not all(p == pts_by_year[0] for p in pts_by_year):
        fail("Les ensembles de points (latitude, longitude) diffèrent d'une année à l'autre.")
    print(f"[OK] 1. Intégrité dataset : {len(df)} lignes, {len(pts_by_year[0])} points × {len(pts_by_year)} ans, 0 NaN, 0 doublon.")
    return df, X_all


def check_no_forbidden_inputs(df: pd.DataFrame) -> None:
    for mode in cl.GROUP_MODES:
        cols = cl.feature_columns(df, mode)
        for forbidden in ("latitude", "longitude", "year"):
            if forbidden in cols:
                fail(f"Variable interdite {forbidden!r} présente dans le jeu {mode!r}.")
    print("[OK] 2. Entrées : latitude, longitude et year absents de tous les jeux de clustering.")


def check_bottleneck_lt_input() -> None:
    ae1 = pd.read_csv(C.TABLES / "03_01_reglage_ae_kmeans.csv")
    if (ae1["bottleneck"] >= 36).any():
        fail("Phase 1 : un goulot AE >= 36 détecté dans 03_01_reglage_ae_kmeans.csv.")

    p2 = pd.read_csv(C.TABLES / "03_02_comparaison_pca.csv")
    ae2 = p2[p2["algo"] == "AE-KMeans"]
    for _, row in ae2.iterrows():
        m = re.search(r"AE\s+(\d+)D->(\d+)D", str(row["espace_propre"]))
        if not m:
            fail(f"Format espace_propre invalide pour AE-KMeans : {row['espace_propre']!r}")
        dim_in, bn = int(m.group(1)), int(m.group(2))
        if dim_in != int(row["dim_entree"]) or bn >= dim_in:
            fail(f"Goulot AE ({bn}) >= dimension d'entrée ({dim_in}) dans {row['mode_acp']} ({row['year']}).")
    print("[OK] 3. Goulot AE : strictement inférieur à la dimension d'entrée dans toutes les configurations.")


def check_md_vs_csv() -> None:
    index_txt = (ROOT / "reports" / "INDEX.md").read_text(encoding="utf-8")

    # Vérifications exactes INDEX.md <-> CSV sources
    p3 = pd.read_csv(C.TABLES / "03_03_classement_algos.csv")
    w = p3[p3["eligible"]].sort_values("rang_moyen").iloc[0]
    expected_rank = f"{w['rang_moyen']:.3f}".replace(".", ",")
    if expected_rank not in index_txt:
        fail(f"Rang moyen du gagnant ({expected_rank}) absent ou incohérent dans reports/INDEX.md.")

    rob4 = pd.read_csv(C.TABLES / "03_04_robustesse_vues.csv").set_index("jeu")
    ari_a = f"{rob4.loc['A', 'ari_vue1_vs_vue2_global']:.3f}".replace(".", ",")
    ari_abc = f"{rob4.loc['A+B+C', 'ari_vue1_vs_vue2_global']:.3f}".replace(".", ",")
    acc_a = f"{rob4.loc['A', 'accord_exact_pct']:.1f}".replace(".", ",")
    acc_abc = f"{rob4.loc['A+B+C', 'accord_exact_pct']:.1f}".replace(".", ",")
    for token, label in (
        (ari_a, "ARI Vue1/Vue2 Jeu A"),
        (ari_abc, "ARI Vue1/Vue2 Jeu A+B+C"),
        (acc_a, "Accord % Vue1/Vue2 Jeu A"),
        (acc_abc, "Accord % Vue1/Vue2 Jeu A+B+C"),
    ):
        if token not in index_txt:
            fail(f"Chiffre {label} ({token}) absent ou incohérent dans reports/INDEX.md.")

    t4 = pd.read_csv(C.TABLES / "03_04_tendances_theilsen_mk.csv")
    c3_slope = t4[(t4["jeu"] == "A") & (t4["vue"] == "Vue2_RefFixe") & (t4["cluster"] == 3)]["theil_sen_pente_pct_an"].iloc[0]
    c3_str = f"{c3_slope:.2f}".replace(".", ",")
    if c3_str not in index_txt:
        fail(f"Pente Theil-Sen C3 Vue2 ({c3_str}) absente ou incohérente dans reports/INDEX.md.")

    print("[OK] 4. Cohérence .md vs CSV : tous les chiffres vérifiés dans reports/INDEX.md correspondent aux CSV.")


def check_index_figures() -> None:
    index_txt = (ROOT / "reports" / "INDEX.md").read_text(encoding="utf-8")
    figs = sorted(set(re.findall(r"reports/figures/[A-Za-z0-9_]+\.png", index_txt)))
    if not figs:
        fail("Aucune figure trouvée dans reports/INDEX.md.")
    missing = [f for f in figs if not (ROOT / f).exists() or (ROOT / f).stat().st_size == 0]
    if missing:
        fail(f"Figures listées dans INDEX.md absentes ou vides : {missing}")
    print(f"[OK] 5. Figures INDEX.md : {len(figs)}/{len(figs)} présentes et non vides.")


def check_seed_reproducibility(df: pd.DataFrame, X_all: np.ndarray) -> None:
    X15 = X_all[(df["year"] == 2015).to_numpy()]

    km1 = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=C.RANDOM_STATE).fit_predict(X15)
    km2 = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=C.RANDOM_STATE).fit_predict(X15)
    if not np.array_equal(km1, km2):
        fail("K-Means non reproductible avec la même graine !")

    Z1, _ = t1.train_autoencoder_with_val(X15, bottleneck=10, hidden_layers=(32,), seed=C.RANDOM_STATE)
    Z2, _ = t1.train_autoencoder_with_val(X15, bottleneck=10, hidden_layers=(32,), seed=C.RANDOM_STATE)
    ae1 = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=C.RANDOM_STATE).fit_predict(Z1)
    ae2 = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=C.RANDOM_STATE).fit_predict(Z2)
    if not np.array_equal(ae1, ae2):
        fail("AE-KMeans non reproductible avec la même graine !")

    print("[OK] 6. Reproductibilité : deux exécutions avec seed=42 donnent exactement les mêmes étiquettes (K-Means et AE-KMeans).")


def main() -> None:
    df, X_all = check_dataset_integrity()
    check_no_forbidden_inputs(df)
    check_bottleneck_lt_input()
    check_md_vs_csv()
    check_index_figures()
    check_seed_reproducibility(df, X_all)
    print("\n[SUCCES] Toutes les vérifications de l'Étape 3 ont réussi.")


if __name__ == "__main__":
    main()
