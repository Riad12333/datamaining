"""Générateur du notebook notebooks/03_clustering.ipynb (sections 0 à 6).

Le notebook ne ré-entraîne rien : il charge uniquement les CSV et figures PNG
produits par src/clustering.py et scripts/run_etape3.py.
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def create_cell(cell_type: str, source: list[str]) -> dict:
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [s + "\n" for s in source],
    }
    if cell_type == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    return cell


def build_notebook() -> dict:
    cells = []

    # Section 0 : Cadre méthodologique & Initialisation
    cells.append(create_cell("markdown", [
        "# Étape 3 — Apprentissage Non Supervisé : Régimes Climatiques et Évolution (2015–2025)",
        "",
        "## 0. Cadre Méthodologique et Protocole",
        "**Pourquoi cette étape :** Identifier année par année des régimes climatiques homogènes en Algérie à partir des profils mensuels de température (`t2m`) et de rayonnement thermique net (`str`) enrichis de descripteurs d'amplitude et de tendance climatique, puis analyser leur stabilité et leur évolution sur la décennie 2015–2025.",
        "",
        "**Règles strictes appliquées :**",
        "- `latitude`, `longitude` et `year` ne sont **jamais** utilisés comme variables de clustering (uniquement pour les cartes et l'interprétation).",
        "- Standardisation **globale** (`StandardScaler` unique sur les 11 années) afin de préserver la comparabilité inter-annuelle.",
        "- Étiquettes renumérotées chaque année par température moyenne croissante (`0` = plus froid).",
        "- Ce notebook charge exclusivement les résultats calculés par `scripts/run_etape3.py` (aucun ré-entraînement, aucune valeur écrite à la main).",
    ]))
    cells.append(create_cell("code", [
        "import sys, pathlib",
        "root_dir = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()",
        "if str(root_dir) not in sys.path:",
        "    sys.path.insert(0, str(root_dir))",
        "",
        "import pandas as pd",
        "from IPython.display import display, Markdown, Image",
        "from src import config as C",
        "from src import clustering as cl",
        "",
        "pd.set_option('display.max_columns', 50)",
        "pd.set_option('display.width', 140)",
    ]))

    # Section 1 : Phase 1 — Jeu de données & contrôles
    cells.append(create_cell("markdown", [
        "## 1. Phase 1 — Jeu de Données, Variables et Contrôles",
        "**Pourquoi cette étape :** Garantir l'absence de valeurs manquantes, de doublons, de dérive spatiale ou d'artefact ECMWF sur `str` (2022–2024) avant toute modélisation.",
    ]))
    cells.append(create_cell("code", [
        "ctrl = pd.read_csv(C.TABLES / '03_controles_dataset.csv')",
        "display(Markdown('### Contrôles du jeu `unsupervised.parquet` :'))",
        "display(ctrl)",
        "",
        "dico = pd.read_csv(C.TABLES / '03_dictionnaire_variables.csv')",
        "display(Markdown('### Dictionnaire des variables (Groupes A, B, C et hors clustering) :'))",
        "display(dico.groupby('groupe')['nom'].count().rename('nb_variables').to_frame())",
        "",
        "display(Image(filename=str(C.FIGURES / '03_anomalie_moyenne_par_annee.png')))",
        "display(Image(filename=str(C.FIGURES / '03_str_controle_ecmwf.png')))",
        "display(Image(filename=str(C.FIGURES / '03_carte_pente_cum_2025.png')))",
        "display(Image(filename=str(C.FIGURES / '03_correlation_groupe_C.png')))",
    ]))
    cells.append(create_cell("markdown", [
        "**Interprétation et limites :** Le jeu couvre exactement 5 351 points identiques sur 11 années complètes (2015–2025, 2026 exclue car incomplète), sans aucun `NaN` ni doublon. La série `str` 2022–2024 ne présente aucune discontinuité artificielle.",
    ]))

    # Section 2 : Phase 2 — Choix de k
    cells.append(create_cell("markdown", [
        "## 2. Phase 2 — Choix du Nombre de Clusters $k$",
        "**Pourquoi cette étape :** Fixer un nombre unique de clusters $k$ comparable d'une année à l'autre en combinant la détection reproductible du coude (méthode de la corde), la silhouette, Davies-Bouldin, Calinski-Harabasz et la stabilité inter-graines (ARI sur 10 graines), complétés par une analyse de sensibilité ($k-1, k, k+1$).",
    ]))
    cells.append(create_cell("code", [
        "df_k = pd.read_csv(C.TABLES / '03_choix_k.csv')",
        "display(Markdown('### Moyenne annuelle par k (2015–2025) :'))",
        "display(df_k[df_k['portee'] != 'ensemble'].groupby('k')[['inertie','silhouette','davies_bouldin','calinski_harabasz','ari_stabilite','est_coude_corde']].mean().round(4))",
        "display(Markdown('### Sur l ensemble empilé (58 861 profils) :'))",
        "display(df_k[df_k['portee'] == 'ensemble'].round(4))",
        "display(Image(filename=str(C.FIGURES / '03_choix_k.png')))",
        "",
        "sens_k = pd.read_csv(C.TABLES / '03_sensibilite_k.csv')",
        "display(Markdown('### Analyse de sensibilité (k-1, k, k+1) :'))",
        "display(sens_k.round(4))",
    ]))
    cells.append(create_cell("markdown", [
        "**Interprétation et limites :** La méthode de la corde place le coude à $k=4$ sur **11/11 années individuelles** (alors que l'ensemble empilé place le coude à $k=3$). La stabilité annuelle à $k=4$ est élevée (ARI > 0.92) et permet une partition climatique fine en 4 zones sans fusionner les sous-régimes sahariens. Limite : $k=3$ reste plus stable globalement.",
    ]))

    # Section 3 : Phase 3 — Les 4 algorithmes
    cells.append(create_cell("markdown", [
        "## 3. Phase 3 — Protocoles des 4 Algorithmes (K-Means, AGNES, DBSCAN, AutoEncoder-KMeans)",
        "**Pourquoi cette étape :** Appliquer quatre paradigmes distincts (centroïdes, hiérarchique Ward, densité sur ACP 95 %, représentation latente non linéaire) année par année et vérifier la cohérence inter-années des centroïdes.",
    ]))
    cells.append(create_cell("code", [
        "coph = pd.read_csv(C.TABLES / '03_agnes_linkage_cophenet.csv')",
        "display(Markdown('### AGNES — Corrélation cophénétique selon le linkage (2020) :'))",
        "display(coph.round(4))",
        "display(Image(filename=str(C.FIGURES / '03_agnes_dendrogramme.png')))",
        "",
        "db_p = pd.read_csv(C.TABLES / '03_dbscan_params_par_annee.csv')",
        "display(Markdown('### DBSCAN — Paramètres retenus par année (ACP 95 %) :'))",
        "display(db_p.round(4))",
        "display(Image(filename=str(C.FIGURES / '03_dbscan_k_distances.png')))",
        "",
        "ae_d = pd.read_csv(C.TABLES / '03_ae_diagnostics.csv')",
        "display(Markdown('### AutoEncoder-KMeans — Erreur de reconstruction et stabilité :'))",
        "display(ae_d.round(4))",
        "",
        "coh = pd.read_csv(C.TABLES / '03_coherence_inter_annees.csv')",
        "display(Markdown('### Cohérence inter-années des centroïdes (vs 2015) :'))",
        "display(coh.groupby('algo')[['correspondance_exacte', 'distance_moyenne_centroides']].mean().round(4))",
    ]))

    # Section 4 : Phase 4 — Comparaison équitable et ablation
    cells.append(create_cell("markdown", [
        "## 4. Phase 4 — Comparaison Équitable et Ablation des Groupes de Variables",
        "**Pourquoi cette étape :** Comparer les 4 modèles dans le **même espace standardisé 36D** (et en complément dans leur espace propre), puis mesurer l'apport réel des variables de tendance (groupe C) par rapport aux profils mensuels seuls (groupe A).",
    ]))
    cells.append(create_cell("code", [
        "scores_moy = pd.read_csv(C.TABLES / '03_scores_moyens.csv')",
        "display(Markdown('### Scores moyens ± écart-type sur les 11 années :'))",
        "display(scores_moy.round(4))",
        "display(Image(filename=str(C.FIGURES / '03_scores_par_annee.png')))",
        "display(Image(filename=str(C.FIGURES / '03_comparaison_algos.png')))",
        "",
        "abl = pd.read_csv(C.TABLES / '03_ablation_resume.csv')",
        "display(Markdown('### Ablation des groupes (A, A+B+C, A+C_t2m et variantes pondérées/ACP) :'))",
        "display(abl.round(4))",
        "",
        "pca_res = pd.read_csv(C.TABLES / '03_pca_comparaison_resume.csv')",
        "display(Markdown('### Comparaison Avec vs Sans PCA (2 algorithmes : K-Means et AGNES Ward, 11 années) :'))",
        "display(pca_res.round(4))",
        "pca_yr = pd.read_csv(C.TABLES / '03_pca_comparaison_par_annee.csv')",
        "display(Markdown('#### Détail sur 2 années représentatives (2020 et 2025) :'))",
        "display(pca_yr[pca_yr['year'].isin([2020, 2025])].round(4))",
        "display(Image(filename=str(C.FIGURES / '03_pca_comparaison.png')))",
        "",
        "timings = pd.read_csv(C.TABLES / '03_temps_execution.csv')",
        "display(Markdown('### Temps d exécution mesurés :'))",
        "display(timings)",
    ]))
    cells.append(create_cell("markdown", [
        "**Interprétation et limites :** Dans l'espace commun 36D, **K-Means** offre le meilleur compromis compacité/séparation, stabilité inter-graines et rapidité. DBSCAN présente une silhouette optimiste (car `eps` est choisi par maximisation de la silhouette) tout en laissant une part de bruit. La comparaison **Avec vs Sans PCA (95 % de variance → 4–5 composantes)** montre que K-Means conserve une partition quasi identique (ARI ≈ 0,98–0,99) avec une meilleure séparation dans l'espace PCA et un gain de temps ; AGNES bénéficie aussi de la PCA en espace réduit mais est plus sensible aux petites perturbations de distance (ARI ≈ 0,65–0,87).",
    ]))

    # Section 5 : Phase 5 — Évolution sur la décennie
    cells.append(create_cell("markdown", [
        "## 5. Phase 5 — Évolution Climatique sur la Décennie 2015–2025",
        "**Pourquoi cette étape :** Suivre les transitions spatiales, les parts de territoire, la pente du cluster le plus chaud et séparer l'effet saisonnier (`A`) de l'effet des tendances (`A+B+C`).",
    ]))
    cells.append(create_cell("code", [
        "stab = pd.read_csv(C.TABLES / '03_stabilite_annuelle.csv')",
        "display(Markdown('### Stabilité et changements d une année à l autre :'))",
        "display(stab.round(4))",
        "",
        "trans = pd.read_csv(C.TABLES / '03_transitions_2015_2025.csv', index_col=0)",
        "display(Markdown('### Matrice de transition 2015 → 2025 :'))",
        "display(trans)",
        "",
        "mig = pd.read_csv(C.TABLES / '03_indicateurs_migration.csv')",
        "display(Markdown('### Indicateurs de migration (pente avec IC 95 %, flux chaud/froid) :'))",
        "display(mig.round(4))",
        "",
        "display(Image(filename=str(C.FIGURES / '03_courbes_saisonnieres_clusters.png')))",
        "display(Image(filename=str(C.FIGURES / '03_cartes_clusters_11_annees.png')))",
        "display(Image(filename=str(C.FIGURES / '03_carte_changements_2015_2025.png')))",
        "display(Image(filename=str(C.FIGURES / '03_evolution_decennie.png')))",
    ]))

    # Section 6 : Phase 6 — Conclusion & Synthèse physique
    cells.append(create_cell("markdown", [
        "## 6. Phase 6 — Synthèse Physique des Clusters et Conclusion",
        "**Pourquoi cette étape :** Associer chaque cluster à une signature climatique et géographique cohérente (Tell/Littoral, Hauts Plateaux/Atlas, Sahara Nord-Central, Sahara Sud) et résumer les limites de l'étude.",
    ]))
    cells.append(create_cell("code", [
        "with open(root_dir / 'reports' / 'sections' / '03_clustering.md', 'r', encoding='utf-8') as f:",
        "    display(Markdown(f.read()))",
    ]))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


if __name__ == "__main__":
    nb = build_notebook()
    out_path = ROOT / "notebooks" / "03_clustering.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Notebook généré : {out_path} ({len(nb['cells'])} cellules)")
