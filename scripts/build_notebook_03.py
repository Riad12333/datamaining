"""Générateur du notebook notebooks/03_clustering.ipynb (structure unifiée, sections 0 à 7 + Annexe).

Le notebook ne ré-entraîne rien : il charge uniquement les CSV et figures PNG
produits par src/ et scripts/run_etape3_complet.py.
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def create_cell(cell_type: str, source: list[str]) -> dict:
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [s + "\n" for s in source[:-1]] + ([source[-1]] if source else []),
    }
    if cell_type == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    return cell


def build_notebook() -> dict:
    cells = []

    # 0. Titre, objectif en 3 lignes, tableau "décisions prises"
    cells.append(create_cell("markdown", [
        "# Étape 3 — Apprentissage non supervisé : régimes climatiques en Algérie (2015–2025)",
        "",
        "**Objectif :** Identifier des régimes climatiques homogènes à partir des profils annuels `t2m` et `str` sans utiliser la localisation ni l'année en entrée, comparer quatre familles d'algorithmes avec et sans ACP, puis analyser l'évolution spatiale sur 2015–2025 sans confondre artefacts méthodologiques et tendance physique.",
        "",
        "| Question | Choix retenu | Preuve |",
        "|---|---|---|",
        "| Données et variables | 58 861 lignes (5 351 pts × 11 ans), `2026` exclue ; comparaison Jeu A (24 var.) vs A+B+C (36 var.) | `03_controles_dataset.csv`, `03_04_robustesse_vues.csv` |",
        "| Réglage des 4 algorithmes | K-Means (`k=4, n_init=10`), AGNES (`ward, k=4`), DBSCAN (`ms=40`, DBCV), AE-KMeans (`(32,), goulot=10`) | `03_01_reglage_*.csv` |",
        "| Réduction de dimension | Comparaison `sans ACP`, `ACP 90 %`, `95 %`, `99 %` évaluée dans l'espace commun 36D | `03_02_comparaison_pca.csv` |",
        "| Choix d'algorithme | `K-Means sans ACP` (rang moyen `4,625`, avance faible : 4/8 retraits LOMO) | `03_03_classement_algos.csv`, `03_03_robustesse_choix.csv` |",
        "| Suivi temporel | Jeu A seul + double vue (Vue 1 hongrois vs Vue 2 référence fixe 2015–2019), correction de Holm | `03_04_tendances_theilsen_mk.csv` |",
    ]))
    cells.append(create_cell("code", [
        "import sys, pathlib",
        "root_dir = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()",
        "if str(root_dir) not in sys.path:",
        "    sys.path.insert(0, str(root_dir))",
        "",
        "import numpy as np",
        "import pandas as pd",
        "from IPython.display import display, Image, Markdown",
        "from src import config as C",
        "",
        "def show_table(df, decimals=3, best_max=(), best_min=()):",
        "    sty = df.style.hide(axis='index')",
        "    num_cols = df.select_dtypes(include='number').columns.tolist()",
        "    fmt = {c: (lambda v, d=(0 if df[c].dropna().mod(1).eq(0).all() else decimals): '—' if pd.isna(v) else f'{v:.{d}f}'.replace('.', ',')) for c in num_cols}",
        "    sty = sty.format(fmt)",
        "    for c in best_max:",
        "        if c in df.columns and df[c].notna().any():",
        "            m = df[c].max()",
        "            sty = sty.apply(lambda s, val=m: ['font-weight: bold' if pd.notna(v) and v == val else '' for v in s], subset=[c])",
        "    for c in best_min:",
        "        if c in df.columns and df[c].notna().any():",
        "            m = df[c].min()",
        "            sty = sty.apply(lambda s, val=m: ['font-weight: bold' if pd.notna(v) and v == val else '' for v in s], subset=[c])",
        "    display(sty)",
    ]))

    # 1. Données
    cells.append(create_cell("markdown", [
        "## 1. Données, variables et contrôle ECMWF",
        "",
        "**Question :** Les profils annuels (2015–2025) sont-ils complets, sans fuite spatiale ni discontinuité majeure de `str` ?",
    ]))
    cells.append(create_cell("code", [
        "ctrl = pd.read_csv(C.TABLES / '03_controles_dataset.csv').rename(columns={",
        "    'nb_lignes': 'Lignes', 'nb_points': 'Points', 'nb_annees': 'Années',",
        "    'nb_nan': 'NaN', 'nb_doublons_point_annee': 'Doublons',",
        "    'nb_features_A': 'Var. A', 'nb_features_ABC': 'Var. A+B+C', 'annee_exclue_incomplete': 'Année exclue',",
        "})[['Lignes', 'Points', 'Années', 'NaN', 'Doublons', 'Var. A', 'Var. A+B+C', 'Année exclue']]",
        "show_table(ctrl, decimals=0)",
        "display(Image(filename=str(C.FIGURES / '03_str_controle_ecmwf.png')))",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** 5 351 points identiques sur 11 années complètes (58 861 lignes, 0 NaN, 0 doublon ; 2026 exclue car arrêtée en septembre).",
        "- **Interprétation :** `latitude`, `longitude` et `year` sont absents des entrées ; `str` montre une légère hausse fin 2022–2024 (période corrigée ECMWF).",
        "- **Décision & limite :** Conserver l'ablation **Jeu A** (24 profils mensuels) face à **Jeu A+B+C** (36 var. incluant les tendances du groupe C).",
    ]))

    # 2. Réglage des 4 algorithmes
    cells.append(create_cell("markdown", [
        "## 2. Réglage des 4 algorithmes (2015 et 2021)",
        "",
        "**Question :** Quels hyperparamètres et quel nombre de clusters retenir sur une année fraîche (2015) et une année chaude (2021) hors période ECMWF ?",
    ]))
    cells.append(create_cell("code", [
        "for fname in [",
        "    '03_01_reglage_kmeans.png',",
        "    '03_01_reglage_agnes.png',",
        "    '03_01_reglage_dbscan.png',",
        "    '03_01_reglage_ae_kmeans.png',",
        "]:",
        "    display(Image(filename=str(C.FIGURES / fname)))",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** K-Means retient `k=4, k-means++, n_init=10` (ARI `0,998` vs `0,854` à `n_init=1`) ; AGNES retient `ward, k=4` (seul linkage non dégénéré) ; DBSCAN retient `min_samples=40` via DBCV (9/110 configs valides, `k=2`, bruit `7–14 %`) ; AE-KMeans retient `(32,), goulot=10` (MSE val `0,0068`, sans surapprentissage).",
        "- **Interprétation :** Sur un gradient climatique continu, les liaisons `single`/`average` enchaînent des outliers (< 2 %) et DBSCAN ne trouve que 2 zones denses.",
        "- **Décision & limite :** Chaque algorithme est comparé avec sa meilleure configuration réglée sans utiliser Silhouette pour choisir `eps`.",
    ]))

    # 3. Comparaison avec et sans ACP
    cells.append(create_cell("markdown", [
        "## 3. Comparaison avec et sans ACP (90 %, 95 %, 99 %)",
        "",
        "**Question :** La réduction de dimension par ACP améliore-t-elle la qualité ou la stabilité dans l'espace commun standardisé à 36 variables ?",
    ]))
    cells.append(create_cell("code", [
        "p2 = pd.read_csv(C.TABLES / '03_02_comparaison_pca.csv')",
        "t2 = p2.groupby(['algo', 'mode_acp_label'], sort=False, as_index=False)[",
        "    ['dim_entree', 'n_clusters', 'bruit', 'plus_petit_cluster_part', 'silhouette', 'davies_bouldin', 'calinski_harabasz', 'dunn', 'dbcv', 'inertie', 'ari_sous_echantillons', 'coherence_spatiale']",
        "].mean()",
        "t2.columns = ['Algorithme', 'Espace', 'Dim.', 'k', 'Bruit', 'Min cl.', 'Silhouette', 'DB', 'CH', 'Dunn', 'DBCV', 'Inertie 36D', 'ARI 80%', 'Coh. spat.']",
        "show_table(t2, decimals=3, best_max=['Silhouette', 'CH', 'Dunn', 'DBCV', 'ARI 80%', 'Coh. spat.'], best_min=['DB', 'Inertie 36D'])",
        "display(Image(filename=str(C.FIGURES / '03_02_comparaison_pca.png')))",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** K-Means obtient la plus faible inertie 36D (`38 942,9` sans ACP) et la meilleure stabilité 80 % (`0,987`) ; AGNES gagne en cohérence spatiale avec `ACP 99 %` (`0,963`) ; l'ACP 90–95 % dégrade DBSCAN (`k` instable : 3 en 2015 vs 2 en 2021).",
        "- **Interprétation :** L'inertie mesurée dans le même espace 36D confirme que K-Means domine les autres partitions, contrairement à l'inertie en espace latent.",
        "- **Décision & limite :** Les métriques géométriques et de densité favorisent des algorithmes opposés (voir tableau des biais ci-dessous).",
    ]))

    # 4. Choix de l'algorithme
    cells.append(create_cell("markdown", [
        "## 4. Choix de l'algorithme et sensibilité aux métriques",
        "",
        "**Question :** Quel algorithme se classe en tête selon la règle fixée a priori, et ce choix résiste-t-il au retrait d'une métrique ou du critère déterministe `ARI graines` ?",
    ]))
    cells.append(create_cell("code", [
        "t_met = pd.read_csv(C.TABLES / '03_02_tableau_metriques.csv').rename(columns={",
        "    'metrique': 'Métrique', 'ce_quelle_mesure': 'Aspect mesuré',",
        "    'meilleur_score_observe': 'Meilleur score observé', 'biais_observe': 'Biais observé',",
        "})",
        "show_table(t_met)",
        "",
        "p3 = pd.read_csv(C.TABLES / '03_03_classement_algos.csv')",
        "t3 = p3[['algo', 'mode_acp_label', 'n_clusters_2015', 'n_clusters_2021', 'eligible', 'motif_exclusion', 'rang_moyen', 'rang_final', 'rang_moyen_sans_ari_graines', 'rang_final_sans_ari_graines']].copy()",
        "t3.columns = ['Algorithme', 'Espace', 'k (2015)', 'k (2021)', 'Éligible', 'Statut', 'Rang moy. (8m)', 'Rang (8m)', 'Rang moy. (sans ARI graines)', 'Rang (7m)']",
        "show_table(t3, decimals=3, best_min=['Rang moy. (8m)', 'Rang moy. (sans ARI graines)'])",
        "display(Image(filename=str(C.FIGURES / '03_03_choix_algorithme.png')))",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** `K-Means sans ACP` est 1er avec (`4,625`) et sans `ARI graines` (`4,143`), devant `DBSCAN sans ACP` (`5,062`, **2 clusters seulement**) et `AGNES ACP 99 %` (`5,062`, 4 clusters). `DBSCAN ACP 90/95 %` sont exclus (`k` différent entre 2015 et 2021).",
        "- **Interprétation :** Retirer `ARI graines` (qui accorde `1,000` d'office aux méthodes déterministes) fait reculer DBSCAN et AGNES du 2e au 4e rang et renforce l'avance de K-Means.",
        "- **Décision & limite :** **Choix retenu, avec une avance faible** : en *leave-one-metric-out*, K-Means gagne 4 retraits sur 8, AGNES 2/8 et DBSCAN 2/8.",
    ]))

    # 5. Application à toutes les années : cartes
    cells.append(create_cell("markdown", [
        "## 5. Cartographie des régimes climatiques (K-Means, 2015–2025)",
        "",
        "**Question :** Quelle est la géographie des 4 régimes retenus et où se situent les transitions entre 2015 et 2025 ?",
    ]))
    cells.append(create_cell("code", [
        "display(Image(filename=str(C.FIGURES / '03_04_cartes_clusters_2015_2025.png')))",
        "display(Image(filename=str(C.FIGURES / '03_04_profils_t2m_str_clusters.png')))",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** Les 4 clusters forment une zonation nord-sud nette : C0 Froid/Littoral (`16,7 °C`), C1 Tempéré/Hauts Plateaux (`21,9 °C`), C2 Chaud/Steppe (`24,0 °C`) et C3 Très chaud/Sahara (`27,3 °C`).",
        "- **Interprétation :** Les transitions (jusqu'à 8 changements sur 10 ans) se concentrent exclusivement aux frontières entre zones climatiques, sans mélange aléatoire.",
        "- **Décision & limite :** La cohérence géographique confirme la pertinence physique de la partition sans jamais avoir fourni `latitude`/`longitude` en entrée.",
    ]))

    # 6. Évolution : deux vues, deux jeux
    cells.append(create_cell("markdown", [
        "## 6. Évolution 2015–2025 : Vue 1 vs Vue 2 et Jeu A vs Jeu A+B+C",
        "",
        "**Question :** Les tendances observées sont-elles robustes au choix des variables (A vs A+B+C), à la méthode de suivi (Vue 1 hongrois vs Vue 2 référence fixe) et à la correction de Holm ?",
    ]))
    cells.append(create_cell("code", [
        "rob_v = pd.read_csv(C.TABLES / '03_04_robustesse_vues.csv').rename(columns={",
        "    'jeu': 'Jeu', 'ari_vue1_vs_vue2_global': 'ARI (Vue 1 vs Vue 2)', 'accord_exact_pct': 'Accord exact (%)',",
        "})",
        "show_table(rob_v, decimals=3, best_max=['ARI (Vue 1 vs Vue 2)', 'Accord exact (%)'])",
        "",
        "tr = pd.read_csv(C.TABLES / '03_04_tendances_theilsen_mk.csv')[",
        "    ['jeu', 'vue', 'cluster', 'theil_sen_pente_pct_an', 'mann_kendall_tau', 'mann_kendall_pvalue', 'mann_kendall_pvalue_holm', 'significatif_holm_5pct']",
        "].copy()",
        "tr.columns = ['Jeu', 'Vue', 'Cluster', 'Pente Theil-Sen (%/an)', 'Tau MK', 'p-value brute', 'p-value Holm', 'Signif. Holm (5 %)']",
        "show_table(tr, decimals=3)",
        "display(Image(filename=str(C.FIGURES / '03_04_evolution_vues_A_vs_ABC.png')))",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** Sur le **Jeu A**, Vue 1 et Vue 2 concordent (`ARI = 0,782`, accord `91,7 %`) contre `0,389` (`67,5 %`) sur **A+B+C** (artefact des variables de tendance C). En Vue 1 Jeu A, le saut de **2022** (`C2` à `15,7 %`, `C1` à `37,3 %`) vient de la discontinuité `str` ECMWF fin 2022 qui décale la partition annuelle.",
        "- **Interprétation :** En Vue 2 (référence fixe), `C3` progresse (`+0,772 %/an`, `p brute = 0,017`) et `C0` recule (`-0,232 %/an`, `p brute = 0,041`), mais **0/16 tendances restent significatives après correction de Holm** (`p_holm >= 0,159`).",
        "- **Décision & limite :** L'expansion apparente du régime très chaud dépend de la vue choisie et ne permet aucune conclusion de changement climatique prouvé sur 11 ans.",
    ]))

    # 7. Limites et conclusion
    cells.append(create_cell("markdown", [
        "## 7. Limites et conclusion",
        "",
        "1. **Choix d'algorithme :** `K-Means sans ACP` (`k=4`) est retenu avec une avance faible (4/8 retraits LOMO), devant `AGNES ACP 99 %` et `DBSCAN sans ACP` (limité à 2 clusters sur ce continuum).",
        "2. **Artefact des descripteurs C :** L'inclusion des anomalies et pentes cumulées (`A+B+C`) dégrade l'accord inter-vues (`67,5 %` vs `91,7 %` sur `A` seul).",
        "3. **Sensibilité à la période corrigée ECMWF :** Fin 2022 modifie la partition annuelle (Vue 1), alors que la référence fixe 2015–2019 (Vue 2) lisse cet effet.",
        "4. **Absence de preuve climatique :** Après correction de Holm sur les 16 tests de Mann-Kendall, aucune tendance des parts de clusters n'est significative à 5 % sur 2015–2025.",
    ]))

    # Annexe
    cells.append(create_cell("markdown", [
        "## Annexe — Diagnostics complémentaires et matrices de transition",
        "",
        "**Question :** Quelles sont les redondances du groupe C, les courbes d'entraînement de l'AE et les transitions exactes 2015 → 2025 ?",
    ]))
    cells.append(create_cell("code", [
        "display(Image(filename=str(C.FIGURES / '03_correlation_groupe_C.png')))",
        "trans = pd.read_csv(C.TABLES / '03_04_transitions_2015_2025.csv')",
        "t_ann = trans[(trans['jeu'] == 'A') & (trans['vue'] == 'Vue2_RefFixe')].pivot(index='de_2015', columns='vers_2025', values='part_ligne_pct').reset_index()",
        "t_ann.columns = ['Cluster 2015', '→ C0 (%)', '→ C1 (%)', '→ C2 (%)', '→ C3 (%)']",
        "show_table(t_ann, decimals=1)",
    ]))
    cells.append(create_cell("markdown", [
        "**Ce qu'on en retient :**",
        "- **Résultat :** En référence fixe (Jeu A), `91,9 %` des points `C0` et `96,7 %` des points `C3` restent dans leur régime entre 2015 et 2025, les migrations se faisant vers les régimes voisins plus chauds (`C2 → C3` : `24,6 %`).",
        "- **Interprétation & limite :** Les variables du groupe C sont fortement corrélées entre elles, ce qui explique le poids excessif de la tendance dans `A+B+C`.",
    ]))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    out = ROOT / "notebooks" / "03_clustering.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook écrit : {out} ({len(nb['cells'])} cellules)")


if __name__ == "__main__":
    main()
