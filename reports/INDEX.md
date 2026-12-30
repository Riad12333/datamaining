# INDEX des figures et tableaux du rapport (20 pages + 10 pages d'annexe)

> **Règle de sélection** : aucune définition, uniquement les figures et tableaux qui justifient une décision méthodologique ou un résultat d'évolution. Charte graphique unique via `src/style.py` (300 dpi, virgule décimale, contour `data/dz.json`).

## Étape 1 — Prétraitement et analyse exploratoire (corps ~4 pages, annexe ~2 pages)

| Fichier | Type | Décision justifiée | Place | Redessiné via CSV ? |
|---|---|---|---|---|
| `reports/figures/01_correlations_spearman.png` | Figure | Suppression de `slhf` (colinéaire à `e`) et `ro` (quasi-nul / colinéaire à `tp`). | Corps | Oui (`01_correlations_spearman.csv`) |
| `reports/figures/01_asymetrie_avant_apres.png` | Figure | Transformation logarithmique de `tp` et `e` (asymétrie extrême). | Corps | Oui (`01_variabilite_asymetrie.csv`) |
| `reports/tables/01_anomalies.csv` | Tableau | Signalement de la discontinuité ECMWF CDS (`2022-09` à `2024-02`). | Corps | — |
| `reports/figures/01_series_temporelles_corrigees.png` | Figure | Validation visuelle de la correction/séparation de la période ECMWF. | Annexe | Non (données mensuelles parquet) |
| `reports/figures/01_comparaison_methodes_frontiere.png` | Figure | Choix de `coarsen(2×2)` avec seuil `>= 2` pixels terrestres. | Annexe | Non (grille spatiale parquet) |
| `reports/figures/01_boxplots_mensuels.png` | Figure | Saisonnalité marquée des 12 mois (justification du profil annuel). | Non utilisé | Non (séries mensuelles parquet) |

## Étape 2 — Classification supervisée (corps ~6 pages, annexe ~3 pages)

| Fichier | Type | Décision justifiée | Place | Redessiné via CSV ? |
|---|---|---|---|---|
| `reports/figures/02_resultats_finaux_barres.png` | Figure | Classement final des 6 modèles sur 6 blocs chronologiques disjoints. | Corps | Oui (`02_resultats_finaux_6modeles.csv`) |
| `reports/figures/02_desequilibre_comparaison.png` | Figure | Rejet du rééchantillonnage agressif au profit du modèle calibré/pondéré. | Corps | Oui (`02_desequilibre_comparaison.csv`) |
| `reports/tables/02_comparaisons_appariees.csv` | Tableau | Tests appariés (McNemar / blocs) prouvant la significativité des écarts. | Corps | — |
| `reports/figures/02_calibration_fiabilite.png` | Figure | Fiabilité des probabilités prédites avant seuillage. | Annexe | Non (courbes non exportées en CSV) |
| `reports/figures/02_matrices_confusion_6modeles.png` | Figure | Structure des erreurs entre classes adjacentes (`froid`/`tempere`/`chaud`). | Annexe | Non (remplacé par CSV confusion) |

## Étape 3 — Apprentissage non supervisé (corps ~10 pages, annexe ~5 pages)

### Phase 1 : Réglage des 4 algorithmes (2015 et 2021, hors bug ECMWF)

| Fichier | Type | Décision justifiée | Place |
|---|---|---|---|
| `reports/figures/03_01_reglage_kmeans.png` | Figure | Choix `k=4`, `init='k-means++'`, `n_init=10` (coude + stabilité ARI `0,998` vs `0,854` à `n_init=1`). | Corps |
| `reports/tables/03_01_reglage_kmeans.csv` | Tableau | Grille complète `k=2..8 × init × n_init` sur 2015 et 2021. | Annexe |
| `reports/figures/03_01_reglage_agnes.png` | Figure | Choix `linkage='ward', k=4` (single/average/complete dégénèrent < 2 % points). | Corps |
| `reports/tables/03_01_reglage_agnes.csv` | Tableau | Corrélation cophénétique et tailles min/max des 4 linkages. | Annexe |
| `reports/figures/03_01_reglage_dbscan.png` | Figure | Choix `min_samples=40` et `eps` via DBCV + contraintes (sans biais Silhouette). | Corps |
| `reports/tables/03_01_reglage_dbscan.csv` | Tableau | Grille complète `min_samples × eps` (9/110 valides, DBCV max `0,564`). | Annexe |
| `reports/figures/03_01_reglage_ae_kmeans.png` | Figure | Choix architecture `(32,)` et goulot `10` (MSE val `0,0068`, pas de surapprentissage). | Corps |
| `reports/tables/03_01_reglage_ae_kmeans.csv` | Tableau | Grille complète `(32)` vs `(64,32) × goulot 2..10 × k=2..8` (5 graines). | Annexe |
| `reports/tables/03_01_reglage_ae_courbes.csv` | Tableau | Courbes de perte train/validation par époque. | Non utilisé (tracé dans figure) |

### Phase 2 : Comparaison avec et sans ACP (espace commun 36D)

| Fichier | Type | Décision justifiée | Place |
|---|---|---|---|
| `reports/figures/03_02_comparaison_pca.png` | Figure | Impact de l'ACP (90 %, 95 %, 99 %) sur Silhouette, DBCV, cohérence spatiale et stabilité. | Corps |
| `reports/tables/03_02_comparaison_pca.csv` | Tableau | Matrice complète `4 algos × 4 espaces × 2 années` (14 métriques dans l'espace 36D). | Annexe |
| `reports/tables/03_02_tableau_metriques.csv` | Tableau | Ce que mesure chaque métrique et quels algorithmes elle favorise ici. | Corps |

### Phase 3 : Choix argumenté de l'algorithme

| Fichier | Type | Décision justifiée | Place |
|---|---|---|---|
| `reports/tables/03_03_regle_decision.md` | Règle | Critères d'éligibilité et 8 métriques fixés avant examen du classement. | Corps |
| `reports/figures/03_03_choix_algorithme.png` | Figure | Classement final (`K-Means sans ACP` 1er, rang moyen `4,625`) et robustesse LOMO (`4/8`). | Corps |
| `reports/tables/03_03_classement_algos.csv` | Tableau | Rangs détaillés et motifs d'exclusion (`DBSCAN acp_90/95` exclus : k différent 3 vs 2). | Annexe |
| `reports/tables/03_03_robustesse_choix.csv` | Tableau | Test leave-one-metric-out : sensibilité au retrait de chaque métrique. | Corps |

### Phase 4 : Évolution 2015–2025 (A seul vs A+B+C, Vue 1 vs Vue 2)

| Fichier | Type | Décision justifiée | Place |
|---|---|---|---|
| `reports/figures/03_04_evolution_vues_A_vs_ABC.png` | Figure | Démontre l'artefact des variables C (`ARI=0,389` vs `0,782` sur A) et compare Vue 1 / Vue 2. | Corps |
| `reports/figures/03_04_cartes_clusters_2015_2025.png` | Figure | Cartographie des 4 régimes (2015, 2021, 2025) et carte des transitions par point. | Corps |
| `reports/figures/03_04_profils_t2m_str_clusters.png` | Figure | Interprétation physique des 4 clusters (`t2m` en °C et `str` en W m⁻²). | Corps |
| `reports/tables/03_04_tendances_theilsen_mk.csv` | Tableau | Pentes Theil-Sen et p-values Mann-Kendall (Vue 1 non signif. vs Vue 2 C3 `+0,77 %/an`). | Corps |
| `reports/tables/03_04_robustesse_vues.csv` | Tableau | Accord quantitatif Vue 1 vs Vue 2 (`91,7 %` sur A contre `67,5 %` sur A+B+C). | Corps |
| `reports/tables/03_04_transitions_2015_2025.csv` | Tableau | Matrices de transition 2015 → 2025 par jeu et par vue. | Annexe |
| `reports/tables/03_04_evolution_parts.csv` | Tableau | Parts annuelles (%) et moyennes `t2m`/`str` par cluster (2015–2025). | Annexe |
| `reports/tables/03_04_changements_par_point.csv` | Tableau | Nombre de transitions par point de grille (5 351 points). | Non utilisé (tracé en carte) |
