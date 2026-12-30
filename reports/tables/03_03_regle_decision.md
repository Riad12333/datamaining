# Règle de décision — Phase 3 (écrite avant examen du classement)

## a) Filtres d'éligibilité (obligatoires sur 2015 et 2021)
Pour chaque couple `(algo, mode_acp)`, la solution est éligible si et seulement si :
1. `n_clusters >= 2` sur les deux années ;
2. `plus_petit_cluster_part >= 0,02` (aucun cluster < 2 % des points) sur les deux années ;
3. `bruit <= 0,20` (au plus 20 % de bruit) sur les deux années ;
4. `n_clusters(2015) == n_clusters(2021)` (nombre de clusters identique sur les deux années).

## b) Rang moyen sur les 8 métriques retenues (moyenne 2015 et 2021 dans l'espace 36D)
Parmi les candidats éligibles, on calcule le rang (1 = meilleur) sur chacune des 8 métriques suivantes, puis le rang moyen :
1. **Silhouette** (max) : compacité intra-cluster vs séparation au voisin le plus proche.
2. **Davies-Bouldin** (min) : séparation des centroïdes rapportée à la dispersion interne.
3. **Calinski-Harabasz** (max) : ratio variance inter / intra-cluster.
4. **Indice de Dunn** (max) : pire ratio séparation / diamètre (détecte les clusters étirés).
5. **DBCV** (max) : validité par densité (équilibre les métriques purement géométriques).
6. **Stabilité graines (ARI)** (max) : reproductibilité face à l'initialisation aléatoire.
7. **Stabilité sous-échantillons 80 % (ARI)** (max) : robustesse aux perturbations d'échantillonnage.
8. **Cohérence spatiale (8 voisins)** (max) : critère géographique indépendant (lat/lon absents des entrées).

## c) Test de robustesse (Leave-One-Metric-Out)
On recalcule le rang moyen et le gagnant en retirant **une métrique à la fois** (8 sous-ensembles de 7 métriques). Le choix est jugé robuste si le gagnant reste identique sur l'ensemble des 8 retraits (ou la proportion de victoires est rapportée).
