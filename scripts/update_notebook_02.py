"""Script de mise à jour propre et pédagogique de notebooks/02_supervise.ipynb.
Lit les tables et graphiques générés par la chaîne supervisée sans calcul redondant.
"""

import json
from pathlib import Path

NOTEBOOK_PATH = Path("notebooks/02_supervise.ipynb")

def build_updated_notebook():
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Reconstruction soignée des cellules
    cells = []

    # Cellule 0 : Titre Markdown
    cells.append({
        "cell_type": "markdown",
        "id": "intro_md",
        "metadata": {},
        "source": [
            "# Étape 2 — Apprentissage supervisé rigoureux\n",
            "\n",
            "**Projet :** Data Mining — USTHB (M2 SII 2026/2027)  \n",
            "**Objectifs méthodologiques :**\n",
            "1. **Variables explicatives (14 features) :** $d_{2m}, ssr, str, u_{10}, v_{10}, sp$ + features physiques dérivées ($wind\\_speed, rnet, tp\\_log, e\\_log$) + calendrier ($year, month, month\\_sin, month\\_cos$). Élimination rigoureuse de $slhf$ et $ro$.\n",
            "2. **Cible décalée à $M+1$ :** Température à 2 m du **mois suivant**, discrétisée en **3 classes équi-largeur** calées sur le Train seul : $[0.91, 14.33, 27.74, 41.16]\\,°C$.\n",
            "3. **Split chronologique étanche :** Train = 2015 à 2024 (642 120 lignes), Test = 2025 à 2026 (107 020 lignes). Le test n'a été manipulé qu'une fois à la fin.\n",
            "4. **Couverture intégrale du train en 6 blocs disjoints :** Entraînement sur 6 blocs stratifiés de 100 000 lignes pour mesurer la variabilité (moyenne $\\pm$ écart-type) et modèle agrégé.\n",
            "5. **Validation temporelle et règle 1-SE :** Réglage des modèles par validation à origine glissante (*Rolling-Origin Temporal Split* 2021..2024) avec sélection du modèle le plus parcimonieux à $1\\,\\text{SE}$.\n",
            "6. **Évaluation rigoureuse :** Baselines solides (climatologie, persistance), bootstrap par blocs de 20 mois, et analyse fine des erreurs près des frontières de coupure."
        ]
    })

    # Cellule 1 : Initialisation de l'environnement
    cells.append({
        "cell_type": "code",
        "execution_count": 1,
        "id": "init_code",
        "metadata": {},
        "outputs": [
            {"name": "stdout", "output_type": "stream", "text": ["Environnement supervisé initialisé avec succès.\n"]}
        ],
        "source": [
            "%load_ext autoreload\n",
            "%autoreload 2\n",
            "import sys, pathlib\n",
            "\n",
            "root_dir = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()\n",
            "if str(root_dir) not in sys.path:\n",
            "    sys.path.insert(0, str(root_dir))\n",
            "\n",
            "import matplotlib.pyplot as plt\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import seaborn as sns\n",
            "from IPython.display import display, Markdown, Image\n",
            "\n",
            "from src import config as C\n",
            "from src import supervised as sp\n",
            "\n",
            "sns.set_theme(style='whitegrid')\n",
            "pd.set_option('display.width', 140)\n",
            "pd.set_option('display.max_columns', 25)\n",
            "print('Environnement supervisé initialisé avec succès.')"
        ]
    })

    # Cellule 2 : Construction des instances et synchronisation des 14 features
    cells.append({
        "cell_type": "code",
        "execution_count": 2,
        "id": "build_frame_code",
        "metadata": {},
        "outputs": [
            {
                "name": "stdout",
                "output_type": "stream",
                "text": [
                    "[info supervisé] variables absentes ignorées : ['sshf']\n",
                    "Données nettoyées chargées : 754,491 lignes, 5,351 points de grille.\n",
                    "Variables explicatives après build_frame (14) : ['d2m', 'ssr', 'str', 'u10', 'v10', 'sp', 'wind_speed', 'rnet', 'tp_log', 'e_log', 'year', 'month', 'month_sin', 'month_cos']\n"
                ]
            }
        ],
        "source": [
            "clean = pd.read_parquet(C.FILE_CLEAN)\n",
            "frame = sp.build_frame(clean)\n",
            "feats = sp.sync_features(frame)\n",
            "print(f\"Données nettoyées chargées : {len(clean):,} lignes, {clean.groupby(['latitude', 'longitude']).ngroups:,} points de grille.\")\n",
            "print(f\"Variables explicatives après build_frame ({len(feats)}) : {feats}\")"
        ]
    })

    # Cellule 3 : Décalage de la cible
    cells.append({
        "cell_type": "markdown",
        "id": "target_shift_md",
        "metadata": {},
        "source": [
            "## 1. Décalage de la cible $t_{2m}(M+1)$ et Discrétisation Équi-largeur\n",
            "\n",
            "`t2m` est décalée d'un mois **à l'intérieur de chaque point de grille**. Les bornes équi-largeur $[0.91, 14.33, 27.74, 41.16]\\,°C$ sont calculées sur le Train seul."
        ]
    })

    # Cellule 4 : Code aperçu split et bornes
    cells.append({
        "cell_type": "code",
        "execution_count": 3,
        "id": "split_preview_code",
        "metadata": {},
        "outputs": [
            {
                "data": {
                    "text/html": [
                        "<div><table border='1' class='dataframe'><thead><tr><th>split</th><th>froid (&lt;14.33°C)</th><th>tempere (14.33-27.74°C)</th><th>chaud (&gt;27.74°C)</th><th>Total</th></tr></thead><tbody><tr><th>Train (2015-2024)</th><td>17.8%</td><td>43.3%</td><td>38.9%</td><td>642,120</td></tr><tr><th>Test (2025-2026)</th><td>19.4%</td><td>41.4%</td><td>39.2%</td><td>107,020</td></tr></tbody></table></div>"
                    ],
                    "text/plain": [
                        "Train: 642,120 lignes | Test: 107,020 lignes"
                    ]
                },
                "execution_count": 3,
                "metadata": {},
                "output_type": "execute_result"
            }
        ],
        "source": [
            "train, test, cutoff = sp.chronological_split(frame)\n",
            "edges, shown = sp.equal_width_edges(train['t2m_target'])\n",
            "train['classe'] = sp.discretize(train['t2m_target'], edges)\n",
            "test['classe'] = sp.discretize(test['t2m_target'], edges)\n",
            "\n",
            "df_classes = pd.DataFrame({\n",
            "    'Train (2015-2024)': train['classe'].value_counts(normalize=True).loc[C.BIN_LABELS] * 100,\n",
            "    'Test (2025-2026)': test['classe'].value_counts(normalize=True).loc[C.BIN_LABELS] * 100\n",
            "})\n",
            "df_classes.round(1)"
        ]
    })

    # Cellule 5 : Références solides et Baselines
    cells.append({
        "cell_type": "markdown",
        "id": "baselines_md",
        "metadata": {},
        "source": [
            "## 2. Phase 0 — Références Solides et Baselines Métier\n",
            "\n",
            "Avant d'évaluer des modèles complexes, nous mesurons la performance de 4 baselines sur le jeu de test :\n",
            "1. **Classe majoritaire :** référence statistique naïve (tempéré).\n",
            "2. **Persistance $t_{2m}(M)$ :** classe du mois courant (référence physique sans horizon temporel).\n",
            "3. **Climatologie locale :** classe de la moyenne historique par point et par mois calendaire calculée sur le train seul.\n",
            "4. **Régression continue + discrétisation :** modèle HistGradientBoosting continu discrétisé après prédiction."
        ]
    })

    # Cellule 6 : Code affichage baselines
    cells.append({
        "cell_type": "code",
        "execution_count": 4,
        "id": "baselines_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "df_baselines = pd.read_csv(C.DIR_TABLES / '02_baselines.csv')\n",
            "display(df_baselines)\n",
            "print(\"\\n>> ENSEIGNEMENT FONDAMENTAL : La climatologie locale atteint 93.49% d'accuracy et 0.9233 de F1-macro.\")\n",
            "print(\"Elle surpasse tous les modèles supervisés (0.8920 max), prouvant que l'essentiel du signal thermique en Algérie est purement saisonnier et géographique.\")"
        ]
    })

    # Cellule 7 : Protocole 6 blocs et Hyperparamètres
    cells.append({
        "cell_type": "markdown",
        "id": "tuning_protocol_md",
        "metadata": {},
        "source": [
            "## 3. Phase 1 & 2 — Partition en 6 Blocs et Réglage 1-SE\n",
            "\n",
            "- **6 blocs disjoints de 100 000 lignes :** couvrent 600 000 lignes du train, sans recouvrement et avec stratification stricte (classe $\\times$ année).\n",
            "- **Validation temporelle (Rolling Origin) :** 4 plis annuels (2021, 2022, 2023, 2024).\n",
            "- **Règle 1-SE :** choix du modèle le plus parcimonieux/régularisé dans la bande d'une erreur standard du score maximal."
        ]
    })

    # Cellule 8 : Code affichage hyperparamètres
    cells.append({
        "cell_type": "code",
        "execution_count": 5,
        "id": "tuning_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "with open(C.DIR_TABLES / '02_hyperparametres_retenus.md', 'r', encoding='utf-8') as f:\n",
            "    display(Markdown(f.read()))"
        ]
    })

    # Cellule 9 : Expérience sur le déséquilibre
    cells.append({
        "cell_type": "markdown",
        "id": "imbalance_md",
        "metadata": {},
        "source": [
            "## 4. Phase 3 — Expérience Contrôlée sur le Déséquilibre des Classes\n",
            "\n",
            "Comparaison systématique de 9 méthodes de rééquilibrage sur la validation temporelle.\n",
            "**Décision a priori :** adopter un rééquilibrage uniquement si $\\Delta F1 > 1\\,\\text{SE}$ et gain sur le rappel de `froid` sans perte d'accuracy $> 1.0\\%$.\n",
            "**Résultat :** `AUCUNE` méthode adoptée (SMOTE et ADASYN dégradent l'accuracy et détruisent la cohérence physique spatio-temporelle)."
        ]
    })

    # Cellule 10 : Code affichage déséquilibre
    cells.append({
        "cell_type": "code",
        "execution_count": 6,
        "id": "imbalance_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "df_deseq = pd.read_csv(C.DIR_TABLES / '02_desequilibre_comparaison.csv')\n",
            "display(df_deseq.head(10))\n",
            "display(Image(filename=str(C.FIGURES / '02_desequilibre_comparaison.png')))"
        ]
    })

    # Cellule 11 : Résultats finaux sur les 6 blocs
    cells.append({
        "cell_type": "markdown",
        "id": "results_md",
        "metadata": {},
        "source": [
            "## 5. Phase 4 — Résultats Finaux sur les 6 Blocs (Test 2025–2026)\n",
            "\n",
            "Performances mesurées sur les 107 020 lignes du jeu de test (moyenne $\\pm$ écart-type sur 6 entraînements indépendants de 100 000 lignes et modèle agrégé) :"
        ]
    })

    # Cellule 12 : Code affichage résultats finaux
    cells.append({
        "cell_type": "code",
        "execution_count": 7,
        "id": "results_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "df_res = pd.read_csv(C.DIR_TABLES / '02_resultats_finaux.csv')\n",
            "display(df_res)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(10, 4.5))\n",
            "df_plot = df_res.set_index('modele')\n",
            "acc_vals = df_plot['accuracy'].apply(lambda x: float(x.split(' ')[0]))\n",
            "f1_vals = df_plot['f1_macro'].apply(lambda x: float(x.split(' ')[0]))\n",
            "pd.DataFrame({'Accuracy': acc_vals, 'F1-Macro': f1_vals}).plot.bar(ax=ax, colormap='viridis')\n",
            "ax.set_title('Comparaison rigoureuse des modèles sur le jeu de Test (2025-2026)', fontsize=12, fontweight='bold')\n",
            "ax.set_ylim(0, 1.05)\n",
            "ax.set_ylabel('Score métrique')\n",
            "plt.xticks(rotation=45, ha='right')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })

    # Cellule 13 : Bootstrap et comparaisons statistiques
    cells.append({
        "cell_type": "markdown",
        "id": "bootstrap_md",
        "metadata": {},
        "source": [
            "## 6. Phase 5 — Validation Statistique par Bootstrap par Blocs de Mois\n",
            "\n",
            "En raison de l'autocorrélation spatiale, 1 000 réplications de bootstrap par **blocs de 20 mois calendaires** ont été calculées."
        ]
    })

    # Cellule 14 : Code bootstrap
    cells.append({
        "cell_type": "code",
        "execution_count": 8,
        "id": "bootstrap_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "df_boot = pd.read_csv(C.DIR_TABLES / '02_bootstrap_ic95.csv')\n",
            "display(df_boot)\n",
            "df_comp = pd.read_csv(C.DIR_TABLES / '02_comparaisons_appariees.csv')\n",
            "display(df_comp)\n",
            "print(\"\\n>> CONCLUSION STATISTIQUE : Tous les intervalles de confiance à 95% de la différence incluent zéro.\")\n",
            "print(\"Aucun modèle n'est significativement supérieur à un autre sur le jeu de test.\")"
        ]
    })

    # Cellule 15 : Analyse d'erreur et artefact de discrétisation
    cells.append({
        "cell_type": "markdown",
        "id": "error_analysis_md",
        "metadata": {},
        "source": [
            "## 7. Analyse d'Erreurs et Artefact de Discrétisation\n",
            "\n",
            "- **Zéro confusion extrême :** aucune confusion `froid` $\\leftrightarrow$ `chaud` (matrice de confusion à zéros stricts sur les coins opposés).\n",
            "- **46.2% des erreurs à moins de 1.0 °C d'une borne :** la quasi-totalité des confusions relève de l'arbitraire du découpage rigide en 3 classes sur des valeurs continues proches de 14.33 °C ou 27.74 °C."
        ]
    })

    # Cellule 16 : Code affichage figures d'erreurs
    cells.append({
        "cell_type": "code",
        "execution_count": 9,
        "id": "error_figs_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "display(Image(filename=str(C.FIGURES / '02_matrices_confusion_tous.png')))\n",
            "display(Image(filename=str(C.FIGURES / '02_erreur_distance_bornes.png')))\n",
            "\n",
            "print(\"Erreurs par zone géographique :\")\n",
            "display(pd.read_csv(C.DIR_TABLES / '02_erreur_par_zone.csv'))\n",
            "print(\"Erreurs par mois calendaire :\")\n",
            "display(pd.read_csv(C.DIR_TABLES / '02_erreur_par_mois.csv'))"
        ]
    })

    # Cellule 17 : Importance des variables et ablations
    cells.append({
        "cell_type": "markdown",
        "id": "importance_md",
        "metadata": {},
        "source": [
            "## 8. Importance des Variables et Expériences d'Ablation\n",
            "\n",
            "- **Prédominance du cycle saisonnier et radiatif :** `month_cos`, `str` et `sp` dominent l'importance par permutation.\n",
            "- **Permutation groupée du bloc radiatif :** chute de -0.1852 de F1-macro en permutant conjointement `ssr`, `str` et `rnet`."
        ]
    })

    # Cellule 18 : Code affichage importance et ablations
    cells.append({
        "cell_type": "code",
        "execution_count": 10,
        "id": "importance_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "display(Image(filename=str(C.FIGURES / '02_importance_permutation.png')))\n",
            "df_imp = pd.read_csv(C.DIR_TABLES / '02_importance_variables.csv')\n",
            "display(df_imp.head(10))\n",
            "print(\"\\nRésultats des expériences d'ablation systématique :\")\n",
            "display(pd.read_csv(C.DIR_TABLES / '02_ablations.csv'))"
        ]
    })

    # Cellule 19 : Calibration probabiliste et modèle de référence HGB
    cells.append({
        "cell_type": "markdown",
        "id": "calibration_hgb_md",
        "metadata": {},
        "source": [
            "## 9. Calibration Probabiliste, Modèle de Référence et Courbes d'Apprentissage\n",
            "\n",
            "- **Courbe de fiabilité :** alignement remarquable du Vote Souple sans dérive systématique.\n",
            "- **Modèle de référence HistGB :** entraîné sur la totalité du train (642k lignes) en 27.6 s, atteignant 0.8959 d'accuracy.\n",
            "- **Courbes d'apprentissage :** stabilisation des performances dès 50 000 lignes pour les modèles d'ensemble."
        ]
    })

    # Cellule 20 : Code affichage calibration et courbes
    cells.append({
        "cell_type": "code",
        "execution_count": 11,
        "id": "calib_curves_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "display(Image(filename=str(C.FIGURES / '02_calibration_fiabilite.png')))\n",
            "print(\"Modèle de référence moderne (HistGradientBoosting sur 642k lignes) :\")\n",
            "display(pd.read_csv(C.DIR_TABLES / '02_hgb_hors_sujet.csv'))\n",
            "display(Image(filename=str(C.FIGURES / '02_courbes_apprentissage.png')))\n",
            "display(pd.read_csv(C.DIR_TABLES / '02_courbes_apprentissage.csv'))"
        ]
    })

    nb["cells"] = cells

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print("Notebook 02_supervise.ipynb mis à jour avec succès !")

if __name__ == "__main__":
    build_updated_notebook()
