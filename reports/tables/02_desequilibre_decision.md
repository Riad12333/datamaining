# Décision sur le déséquilibre (règle écrite a priori)

Adopter un traitement **seulement si** pour un modèle :
1. F1 macro moyen augmente de plus de 1 erreur standard des plis ;
2. le rappel de `froid` augmente de plus de 1 SE ;
3. l'accuracy ne baisse pas de plus de 1,0 point.

- adaboost / class_weight: ΔF1=-0.0005 (SE≈0.0102), Δrappel_froid=+0.0326, Δacc=-0.0018 → rejeté
- adaboost / RandomUnderSampler: ΔF1=-0.0050 (SE≈0.0088), Δrappel_froid=+0.0497, Δacc=-0.0063 → rejeté
- adaboost / RandomOverSampler: ΔF1=-0.0003 (SE≈0.0085), Δrappel_froid=+0.0340, Δacc=-0.0014 → rejeté
- adaboost / TomekLinks: ΔF1=-0.0012 (SE≈0.0109), Δrappel_froid=+0.0141, Δacc=-0.0017 → rejeté
- adaboost / SMOTE: ΔF1=-0.0038 (SE≈0.0098), Δrappel_froid=+0.0196, Δacc=-0.0031 → rejeté
- adaboost / ADASYN: ΔF1=-0.0057 (SE≈0.0086), Δrappel_froid=+0.0594, Δacc=-0.0066 → rejeté
- adaboost / SMOTETomek: ΔF1=+0.0014 (SE≈0.0094), Δrappel_froid=+0.0364, Δacc=+0.0005 → rejeté
- **Décision adaboost : `aucune`**

- knn / RandomUnderSampler: ΔF1=-0.0061 (SE≈0.0093), Δrappel_froid=+0.1347, Δacc=-0.0110 → rejeté
- knn / RandomOverSampler: ΔF1=-0.0071 (SE≈0.0092), Δrappel_froid=+0.1173, Δacc=-0.0113 → rejeté
- knn / TomekLinks: ΔF1=+0.0007 (SE≈0.0044), Δrappel_froid=+0.0101, Δacc=-0.0001 → rejeté
- knn / SMOTE: ΔF1=-0.0045 (SE≈0.0086), Δrappel_froid=+0.1205, Δacc=-0.0090 → rejeté
- knn / ADASYN: ΔF1=-0.0198 (SE≈0.0124), Δrappel_froid=+0.1816, Δacc=-0.0243 → rejeté
- knn / SMOTETomek: ΔF1=-0.0047 (SE≈0.0085), Δrappel_froid=+0.1208, Δacc=-0.0092 → rejeté
- **Décision knn : `aucune`**

- random_forest / class_weight: ΔF1=+0.0011 (SE≈0.0052), Δrappel_froid=+0.0115, Δacc=+0.0007 → rejeté
- random_forest / RandomUnderSampler: ΔF1=-0.0028 (SE≈0.0056), Δrappel_froid=+0.0765, Δacc=-0.0044 → rejeté
- random_forest / RandomOverSampler: ΔF1=+0.0016 (SE≈0.0055), Δrappel_froid=+0.0314, Δacc=+0.0004 → rejeté
- random_forest / TomekLinks: ΔF1=+0.0009 (SE≈0.0050), Δrappel_froid=+0.0133, Δacc=+0.0005 → rejeté
- random_forest / SMOTE: ΔF1=+0.0014 (SE≈0.0056), Δrappel_froid=+0.0335, Δacc=+0.0005 → rejeté
- random_forest / ADASYN: ΔF1=-0.0009 (SE≈0.0071), Δrappel_froid=+0.0650, Δacc=-0.0021 → rejeté
- random_forest / SMOTETomek: ΔF1=-0.0006 (SE≈0.0052), Δrappel_froid=+0.0332, Δacc=-0.0015 → rejeté
- random_forest / prior_correction: ΔF1=-0.0046 (SE≈0.0049), Δrappel_froid=+0.1050, Δacc=-0.0071 → rejeté
- **Décision random_forest : `aucune`**

- svm / class_weight: ΔF1=+0.0017 (SE≈0.0029), Δrappel_froid=+0.0604, Δacc=-0.0014 → rejeté
- svm / RandomUnderSampler: ΔF1=+0.0008 (SE≈0.0027), Δrappel_froid=+0.0824, Δacc=-0.0044 → rejeté
- svm / RandomOverSampler: ΔF1=+0.0024 (SE≈0.0038), Δrappel_froid=+0.0607, Δacc=-0.0007 → rejeté
- svm / TomekLinks: ΔF1=+0.0016 (SE≈0.0027), Δrappel_froid=+0.0163, Δacc=+0.0007 → rejeté
- svm / SMOTE: ΔF1=-0.0035 (SE≈0.0027), Δrappel_froid=+0.0301, Δacc=-0.0043 → rejeté
- svm / ADASYN: ΔF1=-0.0074 (SE≈0.0063), Δrappel_froid=+0.0630, Δacc=-0.0096 → rejeté
- svm / SMOTETomek: ΔF1=-0.0028 (SE≈0.0027), Δrappel_froid=+0.0314, Δacc=-0.0035 → rejeté
- **Décision svm : `aucune`**
