# Prédiction de la classe de température à 2 m sur l'Algérie

**Projet de Data Mining** — USTHB / FI / IASD — M2 SII, 2026-2027
Encadrement : Dr. Houacine & Houacine

Auteur : ‹NOM PRÉNOM› — Date : ‹DATE›
Dépôt : https://github.com/raoufyd/dm

> **⚠ À SUPPRIMER AVANT REMISE.** Ce document est un squelette. Chaque marque
> `‹…›` doit être remplacée par un résultat obtenu sur les **vraies** données
> ERA5-Land. Les tableaux et figures sont produits par
> `python -m scripts.export_assets` dans `reports/tables/` et `reports/figures/`.
> Vérifier `reports/PROVENANCE.txt` : tant qu'il indique « jeu de substitution »,
> aucun chiffre de ce rapport n'est publiable.

---

## Résumé

‹200 mots : objectif, données, méthode, meilleur modèle et son score, principal
enseignement du clustering sur la décennie.›

---

## 1. Introduction

### 1.1 Contexte

La crise climatique impose des prévisions fiables pour orienter les politiques
d'adaptation. Les modèles physiques classiques sont peu performants à basse
résolution spatiale et deviennent coûteux à haute résolution. Les méthodes
d'apprentissage automatique offrent une alternative à la fois efficace et peu
coûteuse en calcul.

### 1.2 Objectifs

1. collecter et prétraiter des données climatiques ;
2. prédire par apprentissage supervisé la **classe** de température à 2 m, la
   variable continue étant d'abord découpée en trois intervalles de même largeur ;
3. identifier par clustering des regroupements naturels dans les données ;
4. évaluer les modèles avec des métriques standard.

### 1.3 Zone d'étude et données

| | |
|---|---|
| Zone | Algérie, emprise `[38.05, -8.65, 18.95, 12.05]` |
| Période | 2015 → 2026 (12 ans, 141 pas de temps mensuels) |
| Source | ERA5-Land monthly averaged reanalysis (Copernicus CDS) |
| Résolution native | 0,1° |
| Résolution après agrégation | 0,2° (blocs 2×2 = 4 pixels, règle de majorité ≥ 50%) |
| Variables | 14 explicatives sélectionnées + la cible `t2m(M+1)` |

---

## 2. Étape 1 — Analyse et prétraitement

> Section **rédigée et à jour**, générée depuis les données par
> `python -m scripts.write_section1`. Contenu complet dans
> [`sections/01_analyse_pretraitement.md`](sections/01_analyse_pretraitement.md) —
> relancer le script après tout changement de jeu de données plutôt que de
> corriger les chiffres à la main.

## 3. Étape 2 — Apprentissage supervisé

### 3.1 Construction des instances

Chaque instance décrit un couple (point de grille, mois) :

- les **14 variables explicatives** issues de la chaîne de prétraitement :
  - Variables physiques d'état et de flux conservées : `d2m`, `ssr`, `str`, `u10`, `v10`, `sp` ;
  - Grandeurs physiques dérivées : `wind_speed` (norme du vent $\sqrt{u_{10}^2 + v_{10}^2}$), `rnet` (rayonnement net `ssr + str`), `tp_log` ($\log(1 + \text{tp})$) et `e_log` ($\log(1 - \text{e})$) ;
  - Composantes calendaires : `year`, `month`, et les projections trigonométriques `month_sin`, `month_cos`.
  *(Les variables colinéaires `slhf` ($\rho=1.000$ avec `e`) et `ro` ($77.5\%$ de zéros, $\rho=0.976$ avec `tp`) ont été éliminées sur le train).*
- La **cible** est la température à 2 m du **mois suivant ($M+1$)**, obtenue par
  `shift(-1)` appliqué *à l'intérieur de chaque point de grille*. Un contrôle
  invalide la cible lorsque deux mois ne se suivent pas consécutivement.

### 3.2 Discrétisation en trois intervalles de même largeur

L'étendue de la cible est divisée en trois intervalles de **largeur égale**
calculés sur le **Train seul** : $[0.91, 14.33, 27.74, 41.16]\,°C$. Les bornes extrêmes
sont ouvertes ($-\infty, +\infty$) pour le test. Cette discrétisation induit un
**déséquilibre modéré des classes** :
- **Froid** ($[< 14.33\,°C]$) : 17.8% (Train) / 19.4% (Test)
- **Tempéré** ($[14.33, 27.74\,°C]$) : 43.3% (Train) / 41.4% (Test)
- **Chaud** ($[\ge 27.74\,°C]$) : 38.9% (Train) / 39.2% (Test)

Le F1 macro et l'accuracy équilibrée sont donc retenus comme critères principaux.

### 3.3 Partitionnement chronologique et prévention des fuites

Les 2 dernières années (2025–2026, **107 020 instances**) constituent le jeu de test,
les 10 premières (2015–2024, **642 120 instances**) le train.
Aucun mélange aléatoire : le test n'a été manipulé qu'une fois, à l'évaluation finale.
Le `StandardScaler` est encapsulé dans un `Pipeline` et ajusté exclusivement sur le train.

Le réglage des hyperparamètres a été effectué par **validation à origine glissante par blocs annuels**
(*Rolling-Origin Temporal Split*) sur 4 plis ($2015 \dots N-1 \to N$ pour $N \in \{2021, 2022, 2023, 2024\}$).

### 3.4 Modèles et Réglage 1-SE

L'entraînement final s'appuie sur une partition en **6 blocs disjoints stratifiés** de 100 000 lignes
couvrant l'ensemble du train, permettant de mesurer la stabilité (moyenne $\pm$ écart-type).

| Modèle | Rôle | Paramètres retenus (Règle 1-SE) | Justification |
|---|---|---|---|
| Classe majoritaire | Référence naïve | Prédit toujours « tempéré » | Score minimal à battre |
| Climatologie locale | Référence métier | Moyenne historique spatio-mensuelle | Référence physique majeure (score test : F1=0.9233, Acc=0.9349) |
| KNN | Non-paramétrique | $k = 101$, pondération par distance, distance de Manhattan, standardisé | $k=101$ lisse la frontière de décision et résiste au bruit local |
| SVM RBF | Marge maximale | Noyau RBF, $C = 0.5$, $\gamma = 0.025$, standardisé | $C=0.5$ maximise la régularisation dans l'intervalle 1-SE |
| Forêt aléatoire | Bagging | 250 arbres, `max_depth = 10`, `min_samples_leaf = 4` | Profondeur bornée pour éviter le sur-apprentissage spatial |
| AdaBoost | Boosting | 50 arbres de profondeur 3, `learning_rate = 0.3` | Stabilité et convergence rapide sans divergence des poids |
| Vote dur | Ensemble majorité | Majorité stricte (KNN + SVM + RF) | Réduit la variance inter-modèles |
| Vote souple pondéré | Ensemble probabiliste | Probabilités a posteriori pondérées [1, 2, 3] | Optimisé sur la validation temporelle |

> **Expérience sur le déséquilibre :** L'évaluation de 9 stratégies de rééquilibrage (SMOTE, ADASYN, etc.)
> a conclu au maintien de la distribution naturelle (`aucune` méthode adoptée) : les méthodes de sur-échantillonnage
> dégradent l'accuracy sans gain significatif sur le F1-macro, et l'Isolation Forest démontre que la classe froide n'est pas une anomalie.

### 3.5 Résultats sur le Test (2025–2026, 107 020 lignes)

Les scores ci-dessous représentent la moyenne et l'écart-type sur les 6 blocs d'entraînement disjoints :

| Modèle | Accuracy | Balanced Acc | F1 Macro | Kappa | Temps Fit (s) |
|---|:---:|:---:|:---:|:---:|:---:|
| **SVM RBF** | **0.8920 $\pm$ 0.0027** | 0.8742 $\pm$ 0.0018 | **0.8720 $\pm$ 0.0032** | **0.8212 $\pm$ 0.0043** | 327.7 |
| **Vote souple pondéré** | 0.8906 $\pm$ 0.0018 | 0.8755 $\pm$ 0.0011 | 0.8685 $\pm$ 0.0021 | 0.8196 $\pm$ 0.0028 | ensemble |
| **Vote souple** | 0.8906 $\pm$ 0.0021 | 0.8763 $\pm$ 0.0016 | 0.8689 $\pm$ 0.0025 | 0.8196 $\pm$ 0.0032 | ensemble |
| **Vote dur** | 0.8907 $\pm$ 0.0019 | 0.8757 $\pm$ 0.0017 | 0.8686 $\pm$ 0.0021 | 0.8197 $\pm$ 0.0030 | ensemble |
| **KNN** | 0.8888 $\pm$ 0.0024 | **0.8782 $\pm$ 0.0022** | 0.8680 $\pm$ 0.0027 | 0.8168 $\pm$ 0.0038 | 0.7 |
| **AdaBoost** | 0.8838 $\pm$ 0.0027 | 0.8664 $\pm$ 0.0052 | 0.8630 $\pm$ 0.0035 | 0.8079 $\pm$ 0.0045 | 30.0 |
| **Forêt aléatoire** | 0.8834 $\pm$ 0.0010 | 0.8700 $\pm$ 0.0011 | 0.8609 $\pm$ 0.0010 | 0.8080 $\pm$ 0.0016 | 10.5 |
| *Baseline majoritaire* | 0.4139 $\pm$ 0.0000 | 0.3333 $\pm$ 0.0000 | 0.1951 $\pm$ 0.0000 | 0.0000 $\pm$ 0.0000 | 0.1 |

**Comparaisons statistiques par Bootstrap (1 000 blocs de 20 mois) :**  
L'intervalle de confiance à 95% de la différence de performance entre modèles englobe toujours zéro
($\Delta(\text{SVM}-\text{KNN}) = [-0.023, +0.029]$, $\Delta(\text{SVM}-\text{RF}) = [-0.008, +0.036]$).
**Aucun modèle n'est significativement supérieur à un autre sur le test.**

**Analyse d'erreurs et matrices de confusion :**  
- Les confusions entre classes extrêmes (`froid` $\leftrightarrow$ `chaud`) sont **strictement nulles (0.00%)**.
- **46.2% des erreurs de classification se situent à moins de 1.0 °C d'une frontière de coupure** ($14.33\,°C$ ou $27.74\,°C$). Ce ne sont pas des incohérences physiques, mais un artefact inhérent à la discrétisation rigide d'une grandeur continue.
- L'accuracy atteint **89.5% dans le Sahara**, contre **86.5% sur le Tell littoral** (orographie côtière complexe). Les mois estivaux (mai à juillet) atteignent 96–98% d'accuracy, tandis que le mois de transition rapide de novembre chute à 70.8%.

**Importance des variables :**  
Le cycle saisonnier (`month_cos`, +0.1730 en permutation), le flux thermique (`str`, +0.0557) et la pression de surface (`sp`, +0.0363) dominent l'explication. La permutation groupée du bloc radiatif (`ssr`, `str`, `rnet`) entraîne une chute de -0.1852 de F1-macro.

### 3.6 Discussion

1. **La domination de la climatologie :** Avec une accuracy de 93.5%, la climatologie locale mensuelle devance le meilleur classifieur (89.2%). Prédire la classe d'un mois revient principalement à modéliser la régularité astronomique annuelle.
2. **Dépendance spatio-temporelle :** L'évaluation par bootstrap par blocs de mois a permis de corriger l'optimisme que causerait un tirage i.i.d. sur des points géographiquement corrélés.
3. **Partition en 6 blocs :** Ce dispositif a permis d'exploiter 100% des données du train pour évaluer le SVM et stabiliser les prédictions par agrégation.

---

## 4. Étape 3 — Clustering

### 4.1 Construction des instances

Une instance est un couple **(année, point de grille)**. Les couples comptant
moins de 12 mois sont écartés. Total : ‹N› instances, ‹M› descripteurs.

| groupe | descripteurs |
|---|---|
| valeurs mensuelles | `t2m_01`…`t2m_12`, `str_01`…`str_12` |
| tendance intra-annuelle | `_mean`, `_std`, `_amplitude`, `_pente` (pente OLS sur les 12 mois) |
| tendance long terme | `_anomalie`, `_derive` |

Les deux derniers descripteurs répondent à la demande de l'énoncé de *capter les
tendances climatiques de long terme* :

- `_anomalie` : écart de la moyenne annuelle du point à sa **normale**, estimée
  sur les ‹BASELINE_YEARS› premières années ;
- `_derive` : pente des moyennes annuelles de ce point sur toute la période.

Sans ces deux descripteurs, deux années de même *forme* saisonnière seraient
indiscernables même si l'une est globalement plus chaude d'un degré — or c'est
précisément le signal recherché.

### 4.2 Deux précautions indispensables à l'analyse d'évolution

**Standardisation globale.** Les variables sont centrées-réduites sur
l'ensemble des années, non année par année. Une standardisation annuelle
effacerait le décalage inter-annuel, c'est-à-dire exactement la quantité que
l'analyse d'évolution cherche à mesurer.

**Renumérotation canonique des étiquettes.** Les étiquettes de K-Means sont
arbitraires : le cluster 0 de 2015 n'a aucun lien avec le cluster 0 de 2016. Les
clusters sont donc renumérotés par température moyenne croissante, ce qui rend
comparables les cartes successives et donne un sens à la matrice de transition.

### 4.3 Choix de k

**Figure 8** — `reports/figures/03_choix_k.png` : courbe du coude et silhouette.
Valeur retenue : k = ‹K›, justification : ‹…›.

### 4.4 Algorithmes

- **K-Means** — partitionnement par minimisation de l'inertie intra-classe.
- **AGNES** — agglomératif ascendant, lien de Ward.
- **DBSCAN** — densité. Le paramètre `eps` est choisi sur la courbe des
  k-distances : balayage des centiles, sélection du `eps` maximisant la
  silhouette sous contrainte d'une part de bruit ≤ ‹DBSCAN_MAX_NOISE›, avec
  repli sur le `eps` le moins bruité donnant au moins deux groupes. DBSCAN opère
  dans l'espace réduit par ACP (95 % de variance) : la notion de densité perd
  son sens en grande dimension.
- **AutoEncoder + K-Means** — un perceptron multicouche de forme (32, ‹b›, 32)
  est entraîné à reconstruire son entrée ; K-Means est ensuite appliqué aux
  activations de la couche goulot. À la différence de l'ACP, qui ne capte que des
  combinaisons linéaires, l'auto-encodeur peut représenter des relations non
  linéaires.

Chaque algorithme est appliqué **indépendamment sur chaque année**.

### 4.5 Résultats

**Tableau 4** — `reports/tables/03_comparaison_algorithmes.md` : nombre de
clusters, part de bruit, silhouette, Calinski-Harabasz, Davies-Bouldin, moyennés
sur les années.

**Figure 9** — `reports/figures/03_metriques_par_annee.png` : stabilité des
métriques dans le temps.

**Figure 10** — `reports/figures/03_cartes_clusters.png` : les quatre
partitionnements pour la dernière année.

**Figure 11** — `reports/figures/03_profils_clusters.png` : profil annuel moyen
de chaque cluster.

> **Comment lire le résultat de DBSCAN.** DBSCAN ne cherche pas k groupes mais
> des zones denses séparées par du vide. Appliqué à un nuage qui est un
> continuum — un gradient régulier sans frontière franche — il renvoie une ou
> deux classes et une forte proportion de bruit. Ce n'est pas un défaut
> d'implémentation : c'est l'information que la structure spatiale est graduelle
> plutôt que séparée en blocs. Comparer sa silhouette à celle de K-Means a donc
> peu de sens, les deux algorithmes ne répondant pas à la même question.
>
> ‹Indiquer ici ce qui est effectivement observé sur les données ERA5 réelles :
> la rupture Tell / Sahara pourrait lui donner prise, contrairement au jeu de
> substitution.›

### 4.6 Évolution sur la décennie

**Tableau 5** — `reports/tables/03_evolution_clusters.md` : effectif, part,
température moyenne et anomalie de chaque cluster, année par année.

**Figure 12** — `reports/figures/03_evolution_clusters.png`.

**Figure 13** — `reports/figures/03_transitions.png` : matrice de transition des
points entre la première et la dernière année.

‹Interprétation attendue : une migration des points vers les clusters plus
chauds et une anomalie moyenne croissante traduiraient un réchauffement.
Quantifier — part des points ayant changé de cluster, sens des transitions,
écart d'anomalie entre la première et la dernière année. Confronter à la
tendance globale mesurée en 2.4 : les deux doivent être cohérentes.›

---

## 5. Conclusion

‹Rappel de la démarche, du meilleur modèle supervisé et de son écart à la
référence, du principal enseignement du clustering. Limites : résolution
dégradée, dépendance spatiale entre instances, horizon de prévision d'un seul
mois, absence de validation croisée temporelle. Pistes : horizons plus longs,
validation croisée glissante, modèles séquentiels.›

---

## 6. Reproductibilité

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m src.download          # nécessite ~/.cdsapirc
python -m src.preprocessing
python -m src.supervised
python -m src.clustering
python -m scripts.export_assets # régénère figures et tableaux
```

Graine aléatoire fixée à `RANDOM_STATE = 42` dans `src/config.py`. Versions des
bibliothèques : `requirements.txt`.

---

## 7. Références

1. Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A. *et al.* (2021). ERA5-Land:
   a state-of-the-art global reanalysis dataset for land applications.
   *Earth System Science Data*, 13(9), 4349–4383.
2. Hersbach, H., Bell, B., Berrisford, P. *et al.* (2020). The ERA5 global
   reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730),
   1999–2049.
3. Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). A density-based
   algorithm for discovering clusters in large spatial databases with noise.
   *Proceedings of KDD-96*, 226–231.
4. Ward, J. H. (1963). Hierarchical grouping to optimize an objective function.
   *Journal of the American Statistical Association*, 58(301), 236–244.
5. Cortes, C., Vapnik, V. (1995). Support-vector networks. *Machine Learning*,
   20(3), 273–297.
6. Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of
   on-line learning and an application to boosting. *Journal of Computer and
   System Sciences*, 55(1), 119–139.
7. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
8. Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation
   and validation of cluster analysis. *Journal of Computational and Applied
   Mathematics*, 20, 53–65.
9. Xie, J., Girshick, R., Farhadi, A. (2016). Unsupervised deep embedding for
   clustering analysis. *Proceedings of ICML*, 478–487.
10. Pedregosa, F., Varoquaux, G., Gramfort, A. *et al.* (2011). Scikit-learn:
    machine learning in Python. *Journal of Machine Learning Research*, 12,
    2825–2830.
11. Hoyer, S., Hamman, J. (2017). xarray: N-D labeled arrays and datasets in
    Python. *Journal of Open Research Software*, 5(1), 10.

> **À vérifier avant remise.** Chaque référence doit avoir été réellement
> consultée et effectivement citée dans le corps du texte. Retirer celles qui ne
> le sont pas plutôt que de gonfler la liste.
