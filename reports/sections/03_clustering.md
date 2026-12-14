# Étape 3 — Apprentissage Non Supervisé : Régimes Climatiques et Évolution (2015–2025)

## 1. Données et Contrôles (Phase 1)
- Jeu généré : `data/processed/unsupervised.parquet` (**58,861** lignes = **5,351** points de grille × **11** années complètes `2015-2025` ; 2026 exclue car incomplète).
- Variables de clustering : **36** variables (Groupe A : 24 mensuelles, Groupe B : 2 amplitudes, Groupe C : 10 tendances). `latitude`, `longitude` et `year` sont strictement exclus du clustering.
- Contrôles : `nb_nan = 0`, `nb_doublons = 0`, `meme_ensemble_de_points = True`, aucune variable à variance nulle.
- Contrôle `str` ECMWF (2022–2024) : aucune marche artificielle détectée (anomalie spatiale moyenne comprise entre -2.27 et +0.30 W m$^{-2}$, en continuité avec 2015–2021 et 2025).

## 2. Choix du nombre de clusters $k$ (Phase 2)
- La méthode reproductible de la corde place le coude à **$k = 4$** sur **11/11 années individuelles** (et à $k=3$ sur l'ensemble empilé).
- Pour $k = 4$ (moyenne annuelle) : Silhouette = **0.3329**, Davies-Bouldin = **1.1077**, Calinski-Harabasz = **4254.9**, Stabilité ARI (10 graines) = **0.9272**.

### Sensibilité ($k-1=3$, $k=4$, $k+1=5$)
|   k | algo   |   silhouette_mean |   silhouette_std |   davies_bouldin_mean |   calinski_mean |
|----:|:-------|------------------:|-----------------:|----------------------:|----------------:|
|   3 | kmeans |          0.34375  |       0.012404   |               1.03475 |         4557.57 |
|   3 | agnes  |          0.321502 |       0.0251831  |               1.00036 |         4147.77 |
|   4 | kmeans |          0.332901 |       0.0143643  |               1.10768 |         4254.88 |
|   4 | agnes  |          0.290541 |       0.0197022  |               1.20513 |         3867.81 |
|   5 | kmeans |          0.347659 |       0.00885628 |               1.01084 |         4092.29 |
|   5 | agnes  |          0.306801 |       0.015351   |               1.07992 |         3668.83 |

## 3. Protocoles des 4 Algorithmes (Phase 3)
- **K-Means** : $k=4$, `n_init=10`, standardisation globale.
- **AGNES (Ward)** : corrélation cophénétique comparée sur 2020 :
| linkage   |   correlation_cophenetique |
|:----------|---------------------------:|
| ward      |                   0.634367 |
| average   |                   0.831718 |
| complete  |                   0.635333 |
| single    |                   0.657111 |
- **DBSCAN** : ACP à 95 % de variance (5 composantes), `min_samples = 10`, `eps` moyen = 0.878 (min 0.663, max 1.147), bruit moyen = 6.21 %. *Note : `eps` étant sélectionné par maximisation de la silhouette sous contrainte de bruit $\le 20\%$, son score de silhouette est optimiste.*
- **AutoEncoder + K-Means** : goulot de taille 6 (`pytorch`), MSE de reconstruction moyenne = 0.0115, stabilité inter-graines ARI = 0.4873.

## 4. Comparaison Équitable et Ablation des Groupes (Phase 4)
| algo      | espace     |   n_clusters_mean |   bruit_mean |   couverture_mean |   silhouette_mean |   silhouette_std |   davies_bouldin_mean |   davies_bouldin_std |   calinski_mean |   calinski_std |   ari_graines |
|:----------|:-----------|------------------:|-------------:|------------------:|------------------:|-----------------:|----------------------:|---------------------:|----------------:|---------------:|--------------:|
| ae_kmeans | commun_36D |                 4 |    0         |          1        |          0.268975 |        0.0343708 |              1.31643  |            0.198449  |        3181.72  |        636.065 |      0.487331 |
| ae_kmeans | propre_AE  |                 4 |    0         |          1        |          0.372343 |        0.0279686 |              0.979977 |            0.0641302 |        3926.62  |        599.153 |      0.487331 |
| agnes     | commun_36D |                 4 |    0         |          1        |          0.290541 |        0.0197022 |              1.20513  |            0.0670876 |        3867.81  |        434.477 |      1        |
| dbscan    | commun_36D |                 4 |    0.0621464 |          0.937854 |          0.35365  |        0.111228  |              0.794507 |            0.191636  |         213.608 |        237.725 |      1        |
| dbscan    | propre_ACP |                 4 |    0.0621464 |          0.937854 |          0.356514 |        0.116011  |              0.689167 |            0.146859  |         222.888 |        250.487 |      1        |
| kmeans    | commun_36D |                 4 |    0         |          1        |          0.332901 |        0.0143643 |              1.10768  |            0.0674056 |        4254.88  |        400.254 |      0.999214 |

### Ablation des groupes de variables (`A`, `A+B+C`, `A+C_t2m`)
- ARI moyen entre `A` (mensuelles seules) et `A+B+C` : **0.5425**.
| jeu_variables   |   n_features |   silhouette_mean |   davies_bouldin_mean |   calinski_mean |   ari_vs_A_mean |
|:----------------|-------------:|------------------:|----------------------:|----------------:|----------------:|
| A               |           24 |          0.358527 |               1.01882 |         6110.81 |        1        |
| A+B+C           |           36 |          0.332901 |               1.10768 |         4254.88 |        0.542511 |
| A+B+C_pond_C_x3 |           36 |          0.323422 |               1.1206  |         3428.54 |        0.313722 |
| A+C_t2m         |           30 |          0.342816 |               1.08418 |         5117.12 |        0.725445 |
| ACP4_A_plus_C   |           14 |          0.345891 |               1.0661  |         5151.27 |        0.785499 |

### Comparaison Avec vs Sans PCA (K-Means et AGNES Ward, 95 % variance)
| algo   | variante          |   n_dims_mean |   variance_expliquee_mean |   inertie_mean |   silhouette_mean |   silhouette_std |   davies_bouldin_mean |   calinski_mean |   ari_vs_sans_pca_mean |   temps_s_mean |
|:-------|:------------------|--------------:|--------------------------:|---------------:|------------------:|-----------------:|----------------------:|----------------:|-----------------------:|---------------:|
| agnes  | avec_PCA_eval_36D |       4.72727 |                  0.960648 |          nan   |          0.299499 |        0.021834  |               1.16904 |         3871.8  |               0.724959 |      0.509558  |
| agnes  | avec_PCA_eval_PCA |       4.72727 |                  0.960648 |          nan   |          0.323149 |        0.0211058 |               1.09413 |         4371.62 |               0.724959 |      0.509558  |
| agnes  | sans_PCA_36D      |      36       |                  1        |          nan   |          0.290541 |        0.0197022 |               1.20513 |         3867.81 |               1        |      0.691981  |
| kmeans | avec_PCA_eval_36D |       4.72727 |                  0.960648 |          nan   |          0.333433 |        0.0141528 |               1.10677 |         4253.81 |               0.97928  |      0.0277887 |
| kmeans | avec_PCA_eval_PCA |       4.72727 |                  0.960648 |        39879.1 |          0.359518 |        0.014276  |               1.03302 |         4852.94 |               0.97928  |      0.0277887 |
| kmeans | sans_PCA_36D      |      36       |                  1        |        45533.4 |          0.332901 |        0.0143643 |               1.10768 |         4254.88 |               1        |      0.293595  |


## 5. Évolution sur la Décennie 2015–2025 (Phase 5 — K-Means)
- Part moyenne des points changeant de cluster d'une année à l'autre : **18.55 %** (ARI consécutif moyen = **0.6724**).
- Entre 2015 et 2025 : **21.29 %** des points ont basculé vers un cluster plus chaud, **18.33 %** vers un cluster plus froid, et **60.38 %** sont restés stables.
- Pente de la part du cluster le plus chaud (Cluster 3) : **+0.471 %/an** (IC 95 % : [-0.479, +1.420] %/an, $p = 0.291$). *Limite : série courte de 11 années.*

## 6. Description Physique des Clusters et Limites
- **Cluster 0** : part moyenne = 12.2 %, $t_{2m}$ moyen = 16.88 °C (janvier 7.00 °C, juillet 28.47 °C), $str$ moyen = -88.86 W m$^{-2}$.
- **Cluster 1** : part moyenne = 28.0 %, $t_{2m}$ moyen = 22.53 °C (janvier 10.04 °C, juillet 34.55 °C), $str$ moyen = -110.42 W m$^{-2}$.
- **Cluster 2** : part moyenne = 25.4 %, $t_{2m}$ moyen = 24.92 °C (janvier 13.38 °C, juillet 34.23 °C), $str$ moyen = -126.90 W m$^{-2}$.
- **Cluster 3** : part moyenne = 34.4 %, $t_{2m}$ moyen = 26.41 °C (janvier 13.96 °C, juillet 36.75 °C), $str$ moyen = -125.70 W m$^{-2}$.

### Limites méthodologiques
1. **Série temporelle courte (11 années, 2015–2025)** : les tendances décennales sont sensibles à la variabilité interannuelle (ex. 2021 et 2024 particulièrement chauds).
2. **Correction ECMWF de `str` (2022–2024)** : vérifiée sans marche artificielle sur les séries spatiales annuelles.
3. **Temps d'exécution mesurés** :
| etape                                 |   temps_s |
|:--------------------------------------|----------:|
| Phase 2 (choix k / sensibilité)       |     75.27 |
| Phase 3 - K-Means (11 ans)            |      0.63 |
| Phase 3 - AGNES Ward (11 ans)         |      7.5  |
| Phase 3 - DBSCAN ACP (11 ans)         |     38.08 |
| Phase 3 - AutoEncoder-KMeans (11 ans) |     93.93 |
| Phase 4 - Ablation groupes            |     31.78 |
| Phase 5 - Évolution & cartes          |      3.27 |
| Total pipeline Étape 3                |    447.29 |
