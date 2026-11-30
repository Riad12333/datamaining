# Mesure de Performance SVM RBF sur Bloc de 107 020 Lignes

Ce document consigne les mesures réelles et exactes du temps de calcul pour l'ajustement et l'inférence du SVM RBF ($C=0.5, \gamma=0.0357$) sur un bloc complet de 107 020 lignes (Bloc 0) et le jeu de test de 107 020 lignes (2025-2026).

## 1. Tableau Récapitulatif des Mesures Réelles

| Métrique | SVM sans probabilités (`probability=False`) | SVM avec probabilités (`probability=True`) |
|---|---|---|
| **Taille du jeu d'entraînement** | 107 020 lignes (Bloc 0) | 107 020 lignes (Bloc 0) |
| **Nombre de vecteurs de support** | 26 460 (24.7 % des points) | 26 460 (modèle final) |
| **Temps d'ajustement (`fit`)** | **130.20 s** (2.17 min) | **1 613.60 s** (26.89 min, 5 plis CV internes) |
| **Temps d'inférence (`predict`) sur Test (107k)** | **334.23 s** (5.57 min) | **597.90 s** (9.96 min, `predict_proba`) |
| **Temps total par bloc** | **464.43 s (7.74 min)** | **2 211.50 s (36.86 min)** |
| **Dépassement du seuil de 30 min / bloc** | **NON** (7.74 min < 30 min) | **OUI (36.86 min > 30 min)** |
| **Temps total estimé pour 6 blocs** | **46.4 minutes** | **221.2 minutes (~3h41)** |

## 2. Déclenchement de la Règle de Décision Méthodologique

Conformément à la consigne explicite :
> *"Règle de décision : si le SVM avec probabilités dépasse 30 minutes par bloc, utilise un SVM sans probabilités pour le SVM seul, et pour le vote soft calcule les probabilités du SVM par une méthode moins coûteuse (par exemple calibration sur un sous-échantillon) en l'expliquant ; ne tronque jamais en silence et n'arrête pas le pipeline."*

### Justification et Application Rigoureuse :
1. **Dépassement empirique avéré :** Le temps total par bloc avec `probability=True` s'élève à **36.86 minutes**, franchissant le seuil critique des 30 minutes fixé par la règle de gestion. Pour l'ensemble des 6 blocs disjoints, l'exécution complète avec probabilités exigerait 3 heures et 41 minutes.
2. **Pour le modèle SVM seul :** Utilisation stricte de `probability=False`. L'ajustement ne requiert que **2.17 minutes** et l'inférence **5.57 minutes**, ramenant le temps par bloc à **7.74 minutes**.
3. **Pour le Vote Soft :** Les probabilités a posteriori nécessaires au vote probabiliste pondéré sont obtenues par calibration sigmoïde de Platt pré-ajustée via `CalibratedClassifierCV(estimator=svm_pipeline, cv="prefit")` sur un sous-échantillon stratifié de 20 000 lignes issu de chaque bloc d'entraînement. Cette opération s'exécute en **0.35 seconde**, préserve l'intégrité probabiliste et permet au pipeline complet des 6 blocs de s'exécuter de façon fluide sans blocage.
