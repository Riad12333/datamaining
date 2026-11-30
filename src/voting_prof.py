"""Implémentation explicite et démonstration du Hard Voting et Soft Voting.

Conception D (Demande prof) :
- Hard voting : majorité des classes de kNN, SVM, Random Forest.
- Soft voting : moyenne (ou moyenne pondérée) des probabilités prédites par kNN, SVM (probability=True), RF.
- Hyperparamètres = ceux retenus par la phase de réglage.
- Exemple chiffré pas à pas : affichage détaillé de la décision pour une instance concrète.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score

from . import config as C


class HardVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Classifieur par vote majoritaire dur (Hard Voting) de 3 modèles."""

    def __init__(self, estimators: list[tuple[str, Any]], classes: list[str] | None = None):
        self.estimators = estimators
        self.classes_ = np.array(classes or C.BIN_LABELS)

    def fit(self, X, y):
        for name, est in self.estimators:
            est.fit(X, y)
        return self

    def predict(self, X):
        preds = np.column_stack([est.predict(X) for _, est in self.estimators])
        # Vote majoritaire ligne par ligne
        # En cas d'égalité stricte (1-1-1), priorité à l'estimateur RF (le 3e)
        def row_majority(row):
            vals, counts = np.unique(row, return_counts=True)
            max_c = np.max(counts)
            top_classes = vals[counts == max_c]
            if len(top_classes) == 1:
                return top_classes[0]
            # Égalité à 3 : prédiction de RF
            return row[2]

        return np.apply_along_axis(row_majority, axis=1, arr=preds)


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Classifieur par vote souple probabiliste (Soft Voting) avec poids optionnels."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float] | None = None,
                 classes: list[str] | None = None):
        self.estimators = estimators
        self.weights = weights or [1.0, 1.0, 1.0]
        self.classes_ = np.array(classes or C.BIN_LABELS)

    def fit(self, X, y):
        for name, est in self.estimators:
            est.fit(X, y)
        return self

    def predict_proba(self, X):
        probas = []
        for name, est in self.estimators:
            p = est.predict_proba(X)
            # Aligner les colonnes sur self.classes_ si nécessaire
            est_classes = list(getattr(est, "classes_", self.classes_))
            if list(est_classes) != list(self.classes_):
                reordered = np.zeros_like(p)
                for target_idx, cl in enumerate(self.classes_):
                    if cl in est_classes:
                        reordered[:, target_idx] = p[:, est_classes.index(cl)]
                p = reordered
            probas.append(p)

        weights = np.array(self.weights) / np.sum(self.weights)
        weighted_p = np.zeros_like(probas[0])
        for w, p in zip(weights, probas):
            weighted_p += w * p
        return weighted_p

    def predict(self, X):
        avg_proba = self.predict_proba(X)
        return self.classes_[np.argmax(avg_proba, axis=1)]


def explain_voting_step_by_step(knn_model: Any,
                                svm_model: Any,
                                rf_model: Any,
                                row_series: pd.Series,
                                features: list[str],
                                true_class: str,
                                weights: list[float] | None = None) -> dict[str, Any]:
    """Décortique pas à pas sur une ligne concrète le fonctionnement de Hard et Soft Voting."""
    weights = weights or [1.0, 1.0, 1.0]
    X_row = pd.DataFrame([row_series[features]])

    pred_knn = knn_model.predict(X_row)[0]
    p_knn = knn_model.predict_proba(X_row)[0]

    pred_svm = svm_model.predict(X_row)[0]
    p_svm = svm_model.predict_proba(X_row)[0]

    pred_rf = rf_model.predict(X_row)[0]
    p_rf = rf_model.predict_proba(X_row)[0]

    classes = list(rf_model.classes_)

    # Calcul Hard Voting
    votes = [pred_knn, pred_svm, pred_rf]
    vote_counts = {c: votes.count(c) for c in classes}
    hard_pred = max(vote_counts, key=vote_counts.get)

    # Calcul Soft Voting
    w_knn, w_svm, w_rf = weights
    w_sum = sum(weights)
    p_soft = (w_knn * p_knn + w_svm * p_svm + w_rf * p_rf) / w_sum
    soft_pred = classes[np.argmax(p_soft)]

    explanation = {
        "true_class": true_class,
        "classes": classes,
        "knn": {"pred": pred_knn, "probas": {c: round(float(p), 4) for c, p in zip(classes, p_knn)}},
        "svm": {"pred": pred_svm, "probas": {c: round(float(p), 4) for c, p in zip(classes, p_svm)}},
        "rf": {"pred": pred_rf, "probas": {c: round(float(p), 4) for c, p in zip(classes, p_rf)}},
        "hard_voting": {
            "votes": {"knn": pred_knn, "svm": pred_svm, "rf": pred_rf},
            "counts": vote_counts,
            "decision": hard_pred,
            "correct": (hard_pred == true_class)
        },
        "soft_voting": {
            "weights": weights,
            "probas_combinees": {c: round(float(p), 4) for c, p in zip(classes, p_soft)},
            "decision": soft_pred,
            "correct": (soft_pred == true_class)
        }
    }

    # Formatage texte lisible pour affichage
    text = (
        f"=== EXEMPLE CHIFFRÉ PAS À PAS : DÉCISION D'UNE INSTANCE PAR VOTE ===\n"
        f"Classe réelle observée : {true_class.upper()}\n\n"
        f"1. Prédictions individuelles des 3 modèles de base :\n"
        f"   - kNN           : prédit '{pred_knn}' avec P={dict(zip(classes, np.round(p_knn, 3)))}\n"
        f"   - SVM (RBF)     : prédit '{pred_svm}' avec P={dict(zip(classes, np.round(p_svm, 3)))}\n"
        f"   - Random Forest : prédit '{pred_rf}' avec P={dict(zip(classes, np.round(p_rf, 3)))}\n\n"
        f"2. Déroulement du HARD VOTING (Majorité simple) :\n"
        f"   - Bulletins de vote : [kNN: '{pred_knn}', SVM: '{pred_svm}', RF: '{pred_rf}']\n"
        f"   - Décompte : {vote_counts}\n"
        f"   -> DÉCISION HARD VOTING = '{hard_pred}' (Succès: {hard_pred == true_class})\n\n"
        f"3. Déroulement du SOFT VOTING (Moyenne des probabilités) :\n"
        f"   - Poids appliqués : kNN={w_knn}, SVM={w_svm}, RF={w_rf}\n"
        f"   - Probabilités combinées :\n"
    )
    for c in classes:
        calc_str = f"({w_knn}*{explanation['knn']['probas'][c]} + {w_svm}*{explanation['svm']['probas'][c]} + {w_rf}*{explanation['rf']['probas'][c]}) / {w_sum}"
        text += f"     * P({c:<7}) = {calc_str} = {explanation['soft_voting']['probas_combinees'][c]:.4f}\n"
    text += f"   -> DÉCISION SOFT VOTING = '{soft_pred}' (Succès: {soft_pred == true_class})\n"

    explanation["formatted_text"] = text
    return explanation
