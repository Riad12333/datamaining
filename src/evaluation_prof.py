"""Module d'évaluation finale rigoureuse des 6 modèles supervisés.

Conception B, C, D & DEMANDE DE LA PROF :
- 6 modèles comparés : kNN, SVM, Random Forest, AdaBoost, Hard Voting, Soft Voting.
- Procédure répétée R=10 fois avec graines fixées sur échantillons stratifiés de taille n.
- Mesure de TOUTES les métriques sur le TEST (107 020 lignes) :
  * accuracy, balanced_acc, f1_macro, f1_pondere
  * précision, rappel, f1 par classe (froid, tempere, chaud)
  * kappa, kappa quadratique pondéré, MCC
  * temps d'ajustement (fit) et temps de prédiction (predict)
- Mesure des métriques sur le TRAIN échantillonné pour évaluer le sur-apprentissage (overfitting).
- Figures : barres avec barres d'erreur (mean ± std), matrices de confusion, ROC et PR multiclasses.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import sampling_prof as SP
from . import supervised as S
from .tuning_prof import compute_all_metrics
from .voting_prof import HardVotingEnsemble, SoftVotingEnsemble


def get_configured_models(params: dict) -> dict:
    """Instancie les 6 modèles avec les hyperparamètres optimisés."""
    knn_p = params.get("knn", {"n_neighbors": 21, "weights": "distance", "metric": "euclidean"})
    svm_p = params.get("svm", {"C": 4.0, "gamma": 0.0714})
    rf_p = params.get("random_forest", {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 2, "max_features": "sqrt"})
    ada_p = params.get("adaboost", {"n_estimators": 200, "learning_rate": 0.3, "max_depth": 3})

    def make_knn():
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=knn_p["n_neighbors"],
                weights=knn_p["weights"],
                metric=knn_p.get("metric", "euclidean"),
                n_jobs=-1,
            )
        )

    def make_svm(proba=False):
        return make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=svm_p["C"],
                gamma=svm_p.get("gamma", "scale"),
                probability=proba,
                cache_size=2000,
                random_state=42,
            )
        )

    def make_rf():
        return RandomForestClassifier(
            n_estimators=rf_p["n_estimators"],
            max_depth=rf_p.get("max_depth", None),
            min_samples_leaf=rf_p.get("min_samples_leaf", 2),
            max_features=rf_p.get("max_features", "sqrt"),
            random_state=42,
            n_jobs=-1,
        )

    def make_ada():
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=ada_p.get("max_depth", 3)),
            n_estimators=ada_p.get("n_estimators", 200),
            learning_rate=ada_p.get("learning_rate", 0.3),
            random_state=42,
        )

    models = {
        "knn": make_knn(),
        "svm": make_svm(proba=True),
        "random_forest": make_rf(),
        "adaboost": make_ada(),
    }
    # Vote Hard et Vote Soft
    models["vote_hard"] = HardVotingEnsemble([
        ("knn", make_knn()),
        ("svm", make_svm(proba=False)),
        ("rf", make_rf()),
    ])
    models["vote_soft"] = SoftVotingEnsemble([
        ("knn", make_knn()),
        ("svm", make_svm(proba=True)),
        ("rf", make_rf()),
    ])

    return models


def run_full_evaluation(train: pd.DataFrame,
                        test: pd.DataFrame,
                        params: dict,
                        n_samples: int = 20_000,
                        n_repeats: int = 10,
                        output_dir: Path | None = None,
                        fig_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Exécute l'évaluation répétée des 6 modèles sur le test et sur le train."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = S.sync_features(train)
    seeds = SP.SEEDS_R10[:n_repeats]
    X_te, y_te = test[features], test["classe"]

    model_names = ["knn", "svm", "random_forest", "adaboost", "vote_hard", "vote_soft"]
    
    # Stockage de toutes les répétitions
    # model -> list of dicts (test metrics)
    test_runs = {m: [] for m in model_names}
    # model -> list of dicts (train metrics)
    train_runs = {m: [] for m in model_names}
    
    # Prédictions et probabilités de la dernière répétition pour tracés ROC/Confusion
    last_preds = {}
    last_probas = {}

    print(f"\n=== Évaluation finale répétée des 6 modèles ({n_repeats} répétitions, n={n_samples:,}) ===")
    print(f"Test officiel intouchable : {len(test):,} lignes (2025-2026)")

    for rep_idx, seed in enumerate(seeds, 1):
        print(f"\n>> Répétition {rep_idx}/{n_repeats} (graine {seed}) :", flush=True)
        sub_tr = SP.sample_stratified(train, n=n_samples, seed=seed)
        X_tr, y_tr = sub_tr[features], sub_tr["classe"]

        models = get_configured_models(params)

        base_models = ["knn", "svm", "random_forest", "adaboost"]
        preds_tr = {}
        probas_tr = {}
        preds_te = {}
        probas_te = {}
        fit_times = {}

        for m_name in base_models:
            model = models[m_name]

            # Mesure fit time
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0
            fit_times[m_name] = fit_time

            # Mesure predict time & scores sur Train (diagnostic sur-apprentissage)
            t0 = time.perf_counter()
            if hasattr(model, "predict_proba"):
                p_tr = model.predict_proba(X_tr)
                probas_tr[m_name] = p_tr
                pred_tr = model.classes_[np.argmax(p_tr, axis=1)]
            else:
                pred_tr = model.predict(X_tr)
            preds_tr[m_name] = pred_tr
            m_tr = compute_all_metrics(y_tr, pred_tr)
            m_tr["temps_fit_s"] = fit_time
            train_runs[m_name].append(m_tr)

            # Mesure predict time & scores sur Test
            t0 = time.perf_counter()
            if hasattr(model, "predict_proba"):
                p_te = model.predict_proba(X_te)
                probas_te[m_name] = p_te
                pred_te = model.classes_[np.argmax(p_te, axis=1)]
            else:
                pred_te = model.predict(X_te)
            pred_time = time.perf_counter() - t0
            preds_te[m_name] = pred_te
            m_te = compute_all_metrics(y_te, pred_te)
            m_te["temps_fit_s"] = fit_time
            m_te["temps_predict_s"] = pred_time
            test_runs[m_name].append(m_te)

            if rep_idx == n_repeats:
                last_preds[m_name] = pred_te
                if hasattr(model, "predict_proba"):
                    last_probas[m_name] = p_te

            print(f"  {m_name:<15} : Test F1={m_te['f1_macro']:.4f} | Acc={m_te['accuracy']:.4f} | "
                  f"Train F1={m_tr['f1_macro']:.4f} (fit {fit_time:.1f}s)", flush=True)

        # Ensemble Hard Voting (majorité simple kNN, SVM, RF)
        fit_t_vote = fit_times["knn"] + fit_times["svm"] + fit_times["random_forest"]
        p_knn_tr, p_svm_tr, p_rf_tr = preds_tr["knn"], preds_tr["svm"], preds_tr["random_forest"]
        pred_tr_vh = np.where(p_knn_tr == p_svm_tr, p_knn_tr, np.where(p_knn_tr == p_rf_tr, p_knn_tr, np.where(p_svm_tr == p_rf_tr, p_svm_tr, p_rf_tr)))
        m_tr_vh = compute_all_metrics(y_tr, pred_tr_vh)
        m_tr_vh["temps_fit_s"] = fit_t_vote
        train_runs["vote_hard"].append(m_tr_vh)

        t0 = time.perf_counter()
        p_knn_te, p_svm_te, p_rf_te = preds_te["knn"], preds_te["svm"], preds_te["random_forest"]
        pred_te_vh = np.where(p_knn_te == p_svm_te, p_knn_te, np.where(p_knn_te == p_rf_te, p_knn_te, np.where(p_svm_te == p_rf_te, p_svm_te, p_rf_te)))
        pred_time_vh = time.perf_counter() - t0
        m_te_vh = compute_all_metrics(y_te, pred_te_vh)
        m_te_vh["temps_fit_s"] = fit_t_vote
        m_te_vh["temps_predict_s"] = pred_time_vh
        test_runs["vote_hard"].append(m_te_vh)
        if rep_idx == n_repeats:
            last_preds["vote_hard"] = pred_te_vh

        print(f"  {'vote_hard':<15} : Test F1={m_te_vh['f1_macro']:.4f} | Acc={m_te_vh['accuracy']:.4f} | "
              f"Train F1={m_tr_vh['f1_macro']:.4f} (fit {fit_t_vote:.1f}s)", flush=True)

        # Ensemble Soft Voting (moyenne des probabilités kNN, SVM, RF)
        classes_order = models["random_forest"].classes_
        pr_soft_tr = (probas_tr["knn"] + probas_tr["svm"] + probas_tr["random_forest"]) / 3.0
        pred_tr_vs = classes_order[np.argmax(pr_soft_tr, axis=1)]
        m_tr_vs = compute_all_metrics(y_tr, pred_tr_vs)
        m_tr_vs["temps_fit_s"] = fit_t_vote
        train_runs["vote_soft"].append(m_tr_vs)

        t0 = time.perf_counter()
        pr_soft_te = (probas_te["knn"] + probas_te["svm"] + probas_te["random_forest"]) / 3.0
        pred_te_vs = classes_order[np.argmax(pr_soft_te, axis=1)]
        pred_time_vs = time.perf_counter() - t0
        m_te_vs = compute_all_metrics(y_te, pred_te_vs)
        m_te_vs["temps_fit_s"] = fit_t_vote
        m_te_vs["temps_predict_s"] = pred_time_vs
        test_runs["vote_soft"].append(m_te_vs)
        if rep_idx == n_repeats:
            last_preds["vote_soft"] = pred_te_vs
            last_probas["vote_soft"] = pr_soft_te

        print(f"  {'vote_soft':<15} : Test F1={m_te_vs['f1_macro']:.4f} | Acc={m_te_vs['accuracy']:.4f} | "
              f"Train F1={m_tr_vs['f1_macro']:.4f} (fit {fit_t_vote:.1f}s)", flush=True)

    # Agrégation des métriques
    summary_rows = []
    overfit_rows = []

    metrics_keys = [
        "accuracy", "balanced_acc", "f1_macro", "f1_pondere",
        "precision_froid", "rappel_froid", "f1_froid",
        "precision_tempere", "rappel_tempere", "f1_tempere",
        "precision_chaud", "rappel_chaud", "f1_chaud",
        "kappa", "kappa_quadratique", "mcc",
        "temps_fit_s", "temps_predict_s"
    ]

    for m_name in model_names:
        row_te = {"modele": m_name}
        row_ov = {"modele": m_name}

        # Test
        for k in metrics_keys:
            vals = [run[k] for run in test_runs[m_name]]
            mean_v, std_v = np.mean(vals), np.std(vals, ddof=1)
            row_te[f"{k}_mean"] = round(float(mean_v), 4)
            row_te[f"{k}_std"] = round(float(std_v), 4)
            row_te[k] = f"{mean_v:.4f} ± {std_v:.4f}"

        # Train vs Test (sur-apprentissage)
        tr_accs = [run["accuracy"] for run in train_runs[m_name]]
        te_accs = [run["accuracy"] for run in test_runs[m_name]]
        tr_f1s = [run["f1_macro"] for run in train_runs[m_name]]
        te_f1s = [run["f1_macro"] for run in test_runs[m_name]]

        gap_acc = np.mean(tr_accs) - np.mean(te_accs)
        gap_f1 = np.mean(tr_f1s) - np.mean(te_f1s)

        row_ov["train_accuracy"] = f"{np.mean(tr_accs):.4f} ± {np.std(tr_accs, ddof=1):.4f}"
        row_ov["test_accuracy"] = f"{np.mean(te_accs):.4f} ± {np.std(te_accs, ddof=1):.4f}"
        row_ov["gap_accuracy"] = round(float(gap_acc), 4)

        row_ov["train_f1_macro"] = f"{np.mean(tr_f1s):.4f} ± {np.std(tr_f1s, ddof=1):.4f}"
        row_ov["test_f1_macro"] = f"{np.mean(te_f1s):.4f} ± {np.std(te_f1s, ddof=1):.4f}"
        row_ov["gap_f1_macro"] = round(float(gap_f1), 4)

        summary_rows.append(row_te)
        overfit_rows.append(row_ov)

    df_test = pd.DataFrame(summary_rows).sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    df_overfit = pd.DataFrame(overfit_rows)

    csv_test = output_dir / "02_resultats_finaux_6modeles.csv"
    md_test = output_dir / "02_resultats_finaux_6modeles.md"
    df_test.to_csv(csv_test, index=False)
    df_test.to_markdown(md_test, index=False)

    csv_over = output_dir / "02_surapprentissage_train_vs_test.csv"
    md_over = output_dir / "02_surapprentissage_train_vs_test.md"
    df_overfit.to_csv(csv_over, index=False)
    df_overfit.to_markdown(md_over, index=False)

    print(f"\n[Livrable] Résultats enregistrés dans {csv_test}")
    print(df_test[["modele", "accuracy", "f1_macro", "f1_pondere", "kappa_quadratique", "mcc", "temps_fit_s"]].to_string(index=False))

    # ==============================================================================
    # TRACÉ DES FIGURES DE QUALITÉ FINALE
    # ==============================================================================
    # 1. Barres comparatives avec barres d'erreur
    plt.figure(figsize=(10, 5))
    x = np.arange(len(df_test))
    width = 0.35
    plt.bar(x - width/2, df_test["accuracy_mean"], width, yerr=df_test["accuracy_std"],
            capsize=4, label="Accuracy", color="royalblue")
    plt.bar(x + width/2, df_test["f1_macro_mean"], width, yerr=df_test["f1_macro_std"],
            capsize=4, label="F1-Macro", color="darkorange")
    plt.xticks(x, df_test["modele"], rotation=30, ha="right", fontsize=10)
    plt.ylabel("Score métrique (Test 2025-2026)")
    plt.title(f"Comparaison rigoureuse des 6 modèles supervisés (R={n_repeats} répétitions, n={n_samples:,})")
    plt.ylim(0.75, 0.95)
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(fig_dir / "02_resultats_finaux_barres.png", dpi=200)
    plt.close()

    # 2. Matrices de confusion des 6 modèles
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    for i, m_name in enumerate(model_names):
        cm = confusion_matrix(y_te, last_preds[m_name], labels=C.BIN_LABELS, normalize="true")
        pd.DataFrame(confusion_matrix(y_te, last_preds[m_name], labels=C.BIN_LABELS),
                     index=C.BIN_LABELS, columns=C.BIN_LABELS).to_csv(output_dir / f"02_confusion_{m_name}.csv")
        ax = axes[i]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3), C.BIN_LABELS)
        ax.set_yticks(range(3), C.BIN_LABELS)
        ax.set_title(f"{m_name} (Normalisée)", fontsize=11, fontweight="bold")
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{cm[r, c]:.2%}", ha="center", va="center",
                        color="white" if cm[r, c] > 0.5 else "black", fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "02_matrices_confusion_6modeles.png", dpi=200)
    plt.close()

    # 3. Courbes ROC et Précision-Rappel multiclasses (One-vs-Rest)
    # Pour les modèles disposant de probabilités : knn, svm, rf, adaboost, vote_soft
    y_test_bin = label_binarize(y_te, classes=C.BIN_LABELS)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5.5))

    for m_name in ["knn", "svm", "random_forest", "adaboost", "vote_soft"]:
        if m_name in last_probas:
            prob = last_probas[m_name]
            # ROC micro-average
            fpr, tpr, _ = roc_curve(y_test_bin.ravel(), prob.ravel())
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, label=f"{m_name} (AUC={roc_auc:.3f})")

            # Precision-Recall micro-average
            prec, rec, _ = precision_recall_curve(y_test_bin.ravel(), prob.ravel())
            ax_pr.plot(rec, prec, label=f"{m_name}")

    ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax_roc.set_xlabel("Taux de faux positifs (FPR)")
    ax_roc.set_ylabel("Taux de vrais positifs (TPR)")
    ax_roc.set_title("Courbes ROC Multiclasses (Micro-Average)")
    ax_roc.legend()
    ax_roc.grid(True, alpha=0.3)

    ax_pr.set_xlabel("Rappel (Recall)")
    ax_pr.set_ylabel("Précision")
    ax_pr.set_title("Courbes Précision-Rappel Multiclasses")
    ax_pr.legend()
    ax_pr.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "02_courbes_roc_pr_6modeles.png", dpi=200)
    plt.close()

    print(f"[Figures] Figures enregistrées dans {fig_dir}")
    return df_test, df_overfit, last_preds
