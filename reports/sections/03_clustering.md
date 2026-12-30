# Étape 3 — Apprentissage non supervisé : régimes climatiques en Algérie (2015–2025)

## 1. Données et variables

L'ensemble non supervisé (`data/processed/unsupervised.parquet`) regroupe **58 861 lignes** (5 351 points de grille × 11 années complètes, 2015–2025 ; 2026 est exclue car arrêtée en septembre), sans aucune valeur manquante ni doublon. Les coordonnées (`latitude`, `longitude`) et l'année (`year`) ne sont jamais fournies en entrée aux algorithmes.

Deux jeux de variables sont comparés après standardisation globale :
- **Jeu A** (24 variables) : profils mensuels `t2m_01..12` (°C) et `str_01..12` (W m⁻²).
- **Jeu A+B+C** (36 variables) : Jeu A + amplitudes intra-annuelles (B) + anomalies et pentes cumulées par rapport à la référence 2015–2019 (C).

## 2. Réglage des quatre algorithmes (2015 et 2021)

Le réglage est effectué sur une année fraîche (`2015`, `t2m` moyenne `23,09 °C`) et une année chaude (`2021`, `24,35 °C`), toutes deux hors de la période corrigée ECMWF (2022–2024) :
- **K-Means** : `k=4`, `init="k-means++"`, `n_init=10` (coude d'inertie à `k=4`, stabilité ARI `0,998` contre `0,854` à `n_init=1`).
- **AGNES** : `linkage="ward"`, `k=4` (seul linkage non dégénéré sur `k=2..8` ; `single`, `average` et `complete` isolent des groupes < 2 % des points).
- **DBSCAN** : `min_samples=40`, `eps` choisi par **DBCV** sous contraintes de validité (`bruit <= 20 %`, `min cluster >= 2 %`, `n_clusters >= 2`), sans utiliser Silhouette. Seules 9/110 configurations sont valides (`DBCV = 0,564` en 2015 à `eps=1,465` ; `0,356` en 2021 à `eps=1,373`), toutes à 2 clusters et 7–14 % de bruit.
- **AE-KMeans** : auto-encodeur PyTorch `(32,)` avec goulot `10` (`< dim_entree`), `k=4`, 5 graines (MSE validation `0,0068`, sans surapprentissage sur les courbes train/validation).

## 3. Comparaison avec et sans ACP (espace commun 36D)

Toutes les métriques (Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn, DBCV, inertie 36D, stabilité graines/80 %, cohérence spatiale des 8 voisins) sont évaluées dans le même espace standardisé à 36 variables :
- **K-Means sans ACP** obtient la plus faible inertie 36D (`38 942,9`) et la plus haute stabilité sur sous-échantillons 80 % (`0,987`), devant `AGNES ACP 99 %` (`40 216,8` en inertie 36D, `0,963` en cohérence spatiale).
- **DBSCAN** domine les métriques de densité et de séparation (DBCV `0,460`, Silhouette `0,508`) mais au prix d'une partition binaire déséquilibrée (2 clusters, plus petit cluster `2,6 %`, `10,3 %` de bruit exclu).
- **AE-KMeans** reste pénalisé par sa variabilité inter-graines (`ARI = 0,514`) et une inertie 36D plus élevée (`47 537,6`).

## 4. Choix argumenté de l'algorithme

La règle de décision (`reports/tables/03_03_regle_decision.md`) a été fixée avant l'examen du classement :
1. `DBSCAN (ACP 90 %)` et `DBSCAN (ACP 95 %)` sont exclus (`k=3` en 2015 vs `k=2` en 2021).
2. **`K-Means sans ACP`** se classe **1er** avec un rang moyen de **`4,625`** sur 8 métriques (et **`4,143`** sans `ARI graines`, qui favorise artificiellement à `1,000` les méthodes déterministes AGNES et DBSCAN), devant `DBSCAN sans ACP` (`5,062`, 2 clusters) et `AGNES ACP 99 %` (`5,062`, 4 clusters).
3. **Sensibilité (*leave-one-metric-out*)** : **choix retenu, avec une avance faible** — K-Means gagne 4 retraits sur 8, AGNES 2/8 (sans Silhouette ou ARI 80 %) et DBSCAN 2/8 (sans Calinski-Harabasz ou Cohérence spatiale).

## 5. Évolution 2015–2025 : Jeu A vs A+B+C et Vue 1 vs Vue 2

- **Artefact du groupe C** : sur le **Jeu A**, Vue 1 (appariement hongrois annuel) et Vue 2 (référence fixe 2015–2019) concordent fortement (`ARI = 0,782`, accord `91,7 %`), contre `0,389` (`67,5 %`) sur **A+B+C**.
- **Anomalie 2022 en Vue 1 (Jeu A)** : `C2` chute à `15,7 %` et `C1` monte à `37,3 %` uniquement en 2022 à cause de la discontinuité `str` ECMWF fin 2022, qui modifie la partition annuelle (l'appariement hongrois reste cohérent).
- **Tendances Theil-Sen et Mann-Kendall** : en Vue 1 (Jeu A), aucune tendance n'est significative (`p >= 0,349`). En Vue 2 (référence fixe), `C3` progresse (`+0,772 %/an`, `p brute = 0,017`) et `C0` recule (`-0,232 %/an`, `p brute = 0,041`), mais **aucune des 16 tendances (0/16) ne reste significative après correction de Holm (`p_holm >= 0,159`)**. Aucune conclusion de changement climatique prouvé ne peut donc être tirée sur 11 ans.
