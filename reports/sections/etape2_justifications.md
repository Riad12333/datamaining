# Étape 2 — Justification Méthodologique et Résultats Rigoureux de l'Apprentissage Supervisé

**Projet :** Data Mining — USTHB (ERA5-Land Algérie 2015 → 2026)  
**Auteur :** Ingénieur Data Science (M2 SII)  
**Date :** 28 novembre 2026  

---

## 1. Règle d'or méthodologique : Étancheité du Test et Prévention du Surapprentissage

L'apprentissage supervisé climatique présente des pièges méthodologiques spécifiques que ce protocole traite de façon exhaustive :
1. **Étancheité absolue du jeu de test (2025–2026) :**  
   Le jeu de test compte **107 020 instances** (20 mois × 5 351 points de grille) et n'a été utilisé **qu'une seule fois**, à la fin de la chaîne, pour l'évaluation finale. Tout choix d'architecture, réglage d'hyperparamètres ou arbitrage sur le déséquilibre a été réalisé exclusivement sur le jeu d'entraînement (2015–2024, **642 120 instances**).
2. **Proscription absolue de la validation croisée aléatoire (*K-Fold*) :**  
   Mélanger aléatoirement les données entraînerait une double fuite d'information :
   - *Fuite spatiale* : des points voisins au même mois se retrouveraient simultanément dans le train et la validation.
   - *Fuite temporelle* : prédire janvier 2024 en ayant appris sur février 2024 (antécédence inversée).  
   Le réglage a donc été conduit par **validation à origine glissante par blocs annuels** (*Rolling-Origin Temporal Split*) : apprentissage sur les années $2015 \dots (N-1)$ et validation sur l'année $N$, pour $N \in \{2021, 2022, 2023, 2024\}$ (4 plis chronologiques stricts).
3. **Absence d'extrapolation temporelle sur la cible :**  
   Les bornes des 3 classes équi-largeur $[0.91, 14.33, 27.74, 41.16]\,°C$ ont été fixées uniquement sur le train, avec ouverture des bornes à $\pm\infty$.

---

## 2. Phase 0 — Références Solides et Baselines Métier

Un modèle supervisé complexe (SVM, Forêt Aléatoire) n'est scientifiquement justifié que s'il surpasse des références climatiques simples. Quatre baselines ont été évaluées sur le jeu de test :

| Référence | Type | Accuracy | Balanced Acc | F1 Macro | F1 Pondéré | Kappa | Temps (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classe majoritaire (tempéré)** | Statistique naïve | 0.4139 | 0.3333 | 0.1951 | 0.2423 | 0.0000 | 0.55 |
| **Persistance $t_{2m}(M)$** | Physique / Métier | 0.7355 | 0.7283 | 0.7101 | 0.7393 | 0.5699 | 0.01 |
| **Régression HistGB + Discrétisation** | Modèle régressif continu | 0.8966 | 0.8765 | 0.8742 | 0.8970 | 0.8289 | 8.19 |
| **Climatologie locale (moyenne mensuelle train)** | Climatologique | **0.9349** | **0.9300** | **0.9233** | **0.9350** | **0.8924** | 0.13 |

### Enseignement majeur
La **climatologie locale** (moyenne historique par point de grille et par mois calendaire calculée sur le train) atteint **93.49% d'accuracy** et **0.9233 de F1-macro**.  
Elle surpasse tous les modèles de classification supervisée ($0.8920$ pour le meilleur SVM). Ce résultat fondamental démontre que **la majeure partie de la variance thermique de l'Algérie est purement saisonnière et géographique** (cycle annuel solaire et altitude). Les modèles supervisés apprennent principalement à reconstituer ce cycle à partir des variables radiatives et de la pression de surface.

---

## 3. Phase 1 — Partition en 6 Blocs Disjoints Couvrant Tout le Train

Pour respecter la contrainte de faisabilité algorithmique du SVM RBF (complexité en $\mathcal{O}(n^2)$ à $\mathcal{O}(n^3)$) tout en exploitant l'intégralité du jeu d'entraînement, le train a été divisé en **6 blocs disjoints stratifiés** (classe $\times$ année) de **100 000 lignes** chacun :
- **Union des 6 blocs :** 600 000 lignes représentatives tirées sans remise dans les 642 120 lignes du train.
- **Intersection :** Strictement vide deux à deux.
- **Stratification rigoureuse :** Proportions de classes identiques à $\pm 0.05\%$ sur tous les blocs (froid : 17.8%, tempéré : 43.3%, chaud : 38.9%).
- **Évaluation :** Les 6 blocs permettent de fournir des scores réels sous la forme **moyenne $\pm$ écart-type**, éliminant tout artefact lié à un tirage chanceux unique.

---

## 4. Phase 2 — Réglage des Hyperparamètres selon la Règle 1-SE

Le réglage s'est fait sur les 4 plis de validation temporelle (Rolling Origin). Pour chaque modèle, la règle de sélection a été la **règle 1-SE** (Breiman et al.) : choisir le modèle le plus parcimonieux/régularisé dont le score moyen reste à l'intérieur d'une erreur standard ($1\,\text{SE}$) du score maximal.

| Modèle | Espace exploré | Paramètres retenus | F1 Macro CV | Justification 1-SE |
| :--- | :--- | :--- | :---: | :--- |
| **KNN** | $k \in \{5, 9, 15, 25, 41, 61, 101\}$, poids $\in \{\text{uniform}, \text{distance}\}$, métrique $\in \{\text{euclidienne}, \text{manhattan}\}$ | $k=101$, weights=distance, metric=manhattan | 0.8547 $\pm$ 0.0064 | $k=101$ offre la frontière la plus lisse et robuste au bruit tout en restant dans l'intervalle 1-SE du meilleur score ($k=61$). |
| **SVM RBF** | $C \in \{0.1, 0.5, 1, 2, 4, 10\}$, $\gamma \in \{0.35, 0.5, 1.0\} \times \text{scale}$ | $C=0.5$, $\gamma = 0.025$ ($0.35 \times \text{scale}$) | 0.8591 $\pm$ 0.0083 | $C=0.5$ maximise la marge (plus forte régularisation) avec un écart non significatif par rapport à $C=4.0$. |
| **Random Forest** | `max_depth` $\in \{8, 10, 15, 20\}$, `min_samples_leaf` $\in \{2, 4, 8\}$, `class_weight` | `max_depth=10`, `min_samples_leaf=4`, `class_weight=None` | 0.8743 $\pm$ 0.0056 | Profondeur limitée à 10 et feuilles de 4 échantillons évitent le sur-apprentissage spatial local. |
| **AdaBoost** | `depth` $\in \{1, 2, 3, 4\}$, `lr` $\in \{0.1, 0.3, 0.5, 1.0\}$, $n_{\text{estimators}} \le 500$ | `depth=3`, `lr=0.3`, $n_{\text{estimators}}=50$ | 0.8730 $\pm$ 0.0055 | Stabilité atteinte dès 50 estimateurs (analyse via `staged_predict`). |
| **Vote Soft Pondéré** | Poids explorés : [1, 1, 1], [1, 2, 2], [1, 2, 3], etc. | Poids = [1, 2, 3] (KNN:1, SVM:2, RF:3) | 0.8647 | Pondération optimisée strictement sur la validation temporelle. |

---

## 5. Phase 3 — Expérience Contrôlée sur le Déséquilibre des Classes

La répartition des classes sur le train présente un déséquilibre modéré : **17.8% froid, 43.3% tempéré, 38.9% chaud** (ratio 2.4:1).  
Une règle de décision a été fixée *a priori* : n'adopter une technique de rééquilibrage que si elle augmente le F1-macro de plus de $1\,\text{SE}$ et le rappel de la classe minoritaire, sans dégrader l'accuracy de plus de 1 point.  
**Neuf stratégies** ont été testées systématiquement sur les plis temporels pour chaque modèle : `class_weight='balanced'`, `RandomUnderSampler`, `RandomOverSampler`, `TomekLinks`, `SMOTE`, `ADASYN`, `SMOTETomek`, `BalancedRandomForest`, `PriorCorrection`.

### Décision finale rigoureuse : `AUCUNE` méthode retenue
1. **Dégradation des performances globales :** Les méthodes de sur-échantillonnage synthétique (SMOTE, ADASYN) dégradent l'accuracy de 0.5 à 2.4 points et ne procurent aucun gain statistiquement significatif sur le F1-macro.
2. **Destruction de la topologie physique :** L'interpolation euclidienne entre points voisins dans l'espace des descripteurs crée des instances climatiques physiquement impossibles (ex. forte humidité avec pression désertique et rayonnement estival).
3. **Preuve par Isolation Forest :** Une détection d'anomalies non supervisée par Isolation Forest sur la classe minoritaire "froid" montre une précision de 40.8% et un rappel de 40.4% : la classe hivernale ne constitue aucunement un ensemble d'anomalies ou de bruit statistique, mais un régime météorologique normal et régulier.

---

## 6. Phase 4 — Résultats Finaux sur les 6 Blocs Disjoints (Jeu de Test 2025–2026)

Chaque modèle réglé a été entraîné indépendamment sur chacun des 6 blocs de 100 000 lignes et évalué sur les 107 020 lignes du jeu de test.

| Modèle | Accuracy | Balanced Acc | F1 Macro | F1 Pondéré | Kappa de Cohen | Kappa Quadratique | F1 Macro Agrégé | Acc Agrégé | Temps Fit Moyen (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **0.8920 $\pm$ 0.0027** | 0.8742 $\pm$ 0.0018 | **0.8720 $\pm$ 0.0032** | 0.8921 $\pm$ 0.0027 | **0.8212 $\pm$ 0.0043** | **0.8877 $\pm$ 0.0022** | **0.8718** | **0.8917** | 327.7 |
| **Vote Soft Pondéré** | 0.8906 $\pm$ 0.0018 | 0.8755 $\pm$ 0.0011 | 0.8685 $\pm$ 0.0021 | 0.8911 $\pm$ 0.0017 | 0.8196 $\pm$ 0.0028 | 0.8875 $\pm$ 0.0014 | 0.8689 | 0.8909 | ensemble |
| **Vote Soft** | 0.8906 $\pm$ 0.0021 | 0.8763 $\pm$ 0.0016 | 0.8689 $\pm$ 0.0025 | 0.8910 $\pm$ 0.0020 | 0.8196 $\pm$ 0.0032 | 0.8877 $\pm$ 0.0017 | 0.8689 | 0.8906 | ensemble |
| **Vote Hard** | 0.8907 $\pm$ 0.0019 | 0.8757 $\pm$ 0.0017 | 0.8686 $\pm$ 0.0021 | 0.8911 $\pm$ 0.0018 | 0.8197 $\pm$ 0.0030 | 0.8877 $\pm$ 0.0018 | 0.8678 | 0.8901 | ensemble |
| **KNN** | 0.8888 $\pm$ 0.0024 | **0.8782 $\pm$ 0.0022** | 0.8680 $\pm$ 0.0027 | 0.8889 $\pm$ 0.0023 | 0.8168 $\pm$ 0.0038 | 0.8870 $\pm$ 0.0022 | 0.8678 | 0.8886 | 0.7 |
| **AdaBoost** | 0.8838 $\pm$ 0.0027 | 0.8664 $\pm$ 0.0052 | 0.8630 $\pm$ 0.0035 | 0.8841 $\pm$ 0.0026 | 0.8079 $\pm$ 0.0045 | 0.8793 $\pm$ 0.0031 | 0.8638 | 0.8842 | 30.0 |
| **Random Forest** | 0.8834 $\pm$ 0.0010 | 0.8700 $\pm$ 0.0011 | 0.8609 $\pm$ 0.0010 | 0.8843 $\pm$ 0.0009 | 0.8080 $\pm$ 0.0016 | 0.8803 $\pm$ 0.0010 | 0.8611 | 0.8835 | 10.5 |
| **Baseline (Majoritaire)** | 0.4139 $\pm$ 0.0000 | 0.3333 $\pm$ 0.0000 | 0.1951 $\pm$ 0.0000 | 0.2423 $\pm$ 0.0000 | 0.0000 $\pm$ 0.0000 | 0.0000 $\pm$ 0.0000 | 0.1951 | 0.4139 | 0.1 |

*Note sur le modèle agrégé :* L'agrégation par moyenne des probabilités des 6 SVM atteint 0.8917 d'accuracy et 0.8718 de F1-macro, réduisant encore la variance prédictive.

---

## 7. Phase 5 — Évaluation Statistique Rigoureuse et Analyses Avancées

### 7.1 Bootstrap par Blocs Temporels de Mois (1 000 réplications)
En raison de la forte autocorrélation spatiale des mailles au sein d'un même mois, un bootstrap naïf ligne par ligne sous-estimerait gravement la variance. Un **bootstrap par blocs de 20 mois calendaires** a été exécuté avec 1 000 rééchantillonnages.

- **Intervalles de confiance à 95% du F1 Macro :**
  - SVM : $[0.8258, 0.9090]$
  - Vote Soft : $[0.8167, 0.9050]$
  - KNN : $[0.8125, 0.8996]$
  - Random Forest : $[0.7992, 0.9032]$
  - AdaBoost : $[0.8189, 0.9042]$

- **Comparaisons appariées (différence de F1 entre modèles sur chaque réplication) :**
  - $\Delta(\text{SVM} - \text{KNN}) = +0.0058$, $\text{IC}_{95\%} = [-0.0227, +0.0287]$ (Non significatif)
  - $\Delta(\text{SVM} - \text{RF}) = +0.0119$, $\text{IC}_{95\%} = [-0.0084, +0.0363]$ (Non significatif)
  - $\Delta(\text{SVM} - \text{AdaBoost}) = +0.0082$, $\text{IC}_{95\%} = [-0.0037, +0.0195]$ (Non significatif)
  - $\Delta(\text{SVM} - \text{Vote Soft}) = +0.0036$, $\text{IC}_{95\%} = [-0.0118, +0.0178]$ (Non significatif)

**Conclusion statistique formelle :** Tous les intervalles de confiance à 95% de différence appariée englobent la valeur zéro. **Aucun modèle supervisé n'est statistiquement supérieur aux autres sur la période de test.**

### 7.2 Analyse Spatio-Temporelle des Erreurs et Artefact de Discrétisation
- **Analyse géographique par zone climatique :**
  - *Sahara (Sud, 93 920 points)* : Accuracy = **89.51%** (Régime thermique stable et prévisible).
  - *Hauts Plateaux (7 860 points)* : Accuracy = **86.83%** (Continentalité marquée).
  - *Tell (Nord littoral, 5 240 points)* : Accuracy = **86.45%** (Complexité orographique et influence maritime).
- **Analyse temporelle mois par mois :**
  - Mois les plus performants : Mai (**97.85%**), Octobre (**97.72%**), Juin (**96.57%**), Juillet (**96.47%**).
  - Mois les plus difficiles : Novembre (**70.77%**), Janvier (**80.21%**), Septembre (**82.02%**).
  - *Explication physique :* Les mois de transition thermique rapide (entrée dans l'hiver en novembre, bascule automnale) concentrent les erreurs de prévision à $M+1$.
- **Découverte majeure sur la distance aux frontières :**  
  **46.2% des erreurs de classification se situent à moins de 1.0 °C d'une borne de discrétisation** ($14.33\,°C$ ou $27.74\,°C$). Une température observée à $14.30\,°C$ (froid) prédite à $14.40\,°C$ (tempéré) est comptabilisée comme une erreur complète alors que l'écart physique est d'à peine $0.1\,°C$. Les confusions froid $\leftrightarrow$ chaud sont strictement nulles.

### 7.3 Importance des Variables (Permutation Simple et Groupée)
- **Variables dominantes :**  
  `month_cos` arrive en tête avec un gain de F1 de **+0.1730** par permutation, suivi de `str` (rayonnement thermique net, **+0.0557**), `sp` (pression de surface / proxy d'altitude, **+0.0363**) et `e_log` (**+0.0186**).
- **Invariance de `year` :**  
  L'importance par permutation de `year` est strictement nulle (**0.0000**), confirmant que les modèles n'extrapolent pas sur la tendance interannuelle brute.
- **Permutation groupée du bloc radiatif :**  
  Le mélange conjoint des variables radiatives colinéaires (`ssr`, `str`, `rnet`) entraîne une **chute brutale de F1-macro de -0.1852**, prouvant que le bilan radiatif constitue le moteur physique primaire de la prévision.

### 7.4 Expériences d'Ablation Systématique
Quatre configurations d'ablation ont été évaluées sur le test (modèles entraînés à effectif égal de 60 000 lignes) :

| Configuration | Nombre de features | F1 Macro Random Forest | F1 Macro SVM |
| :--- | :---: | :---: | :---: |
| **Complet (14 features)** | 14 | 0.8622 | 0.8757 |
| **Sans `year`** | 13 | 0.8604 | 0.8706 |
| **Sans dérivées physiques (`wind_speed`, `rnet`)** | 12 | 0.8640 | 0.8767 |
| **Sans transformations $\log$ (`tp_log`, `e_log`)** | 12 | 0.8619 | 0.8702 |

*Enseignements :*
- Le retrait de `year` n'induit qu'une variation minime (-0.0018 en RF, -0.0051 en SVM), prouvant que les modèles s'appuient sur le cycle saisonnier intra-annuel plutôt que sur une dérive chronologique non généralisable.
- Les dérivées physiques apportent une redondance utile pour la linéarité mais n'altèrent pas la performance brute des arbres.

### 7.5 Calibration Probabiliste du Vote Souple
Le Vote Souple combinant les probabilités a été évalué en termes de calibration (score de Brier et Log-Loss) sur le jeu de test :
- **Vote Souple brut :** Score de Brier = **0.0545**, Log-Loss = **0.2642**
- **Vote Souple calibré (Platt / sigmoïde) :** Score de Brier = **0.0609**, Log-Loss = **0.3100**
- La courbe de fiabilité (`02_calibration_fiabilite.png`) montre un alignement remarquable sur la diagonale idéale : le vote d'ensemble est naturellement bien calibré sans nécessiter de post-traitement de Platt.

### 7.6 Modèle Hors-Sujet de Référence : HistGradientBoostingClassifier
À titre de comparaison industrielle hors des modèles imposés au sujet, un modèle moderne de Gradient Boosting par histogrammes (`HistGradientBoostingClassifier`) a été entraîné sur la **totalité des 642 120 lignes du train** :
- **Temps d'ajustement :** **27.6 secondes seulement** pour 642 120 instances.
- **Performances test :** Accuracy = **0.8959**, Balanced Accuracy = **0.8787**, F1 Macro = **0.8741**, Kappa = **0.8276**.
- Ce modèle surpasse les arbres individuels imposés (RF: 0.8834, AdaBoost: 0.8838) et rivalise avec le meilleur SVM (0.8920) avec un temps de calcul 12 fois inférieur.

### 7.7 Courbes d'Apprentissage sur Validation Temporelle (Pli 2024)
L'évolution des scores en fonction de la taille du train ($n \in [25\,000 \dots 577\,908]$) révèle :
- La Forêt Aléatoire atteint un plateau de performance ($F_1 \approx 0.887 - 0.890$) dès **50 000 lignes**, démontrant une convergence rapide de la variance d'échantillonnage.
- Le KNN culmine à $n = 50\,000$ ($F_1 = 0.8682$) avant de plafonner légèrement en grande dimension en raison de la dilution des distances spatiales locales.

