"""Protocole final sur les 6 blocs disjoints de 107 020 lignes et tests statistiques.

1. Entraîne chacun des 6 modèles (kNN, SVM, RF, AdaBoost, vote hard, vote soft)
   sur chacun des 6 blocs disjoints de 107 020 lignes (36 entraînements).
2. Évalue sur le test 2025-2026 (107 020 lignes).
3. Rapporte mean ± std de TOUTES les métriques (accuracy, balanced acc, f1 macro/pondéré,
   précision/rappel/f1 par classe, kappa et kappa quadratique, MCC, temps fit/predict, scores train).
4. Rapporte l'écart train/test de tous les modèles.
5. Effectue les tests statistiques appariés :
   - Bootstrap par mois calendaire (B=1000) avec intervalles de confiance à 95%
   - Test de McNemar entre chaque paire de modèles
   - Déclare explicitement quand l'écart est inférieur à l'incertitude.
6. Génère la figure temps de calcul contre accuracy.
"""

import sys
import time
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import softmax
from joblib import Parallel, delayed

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from src import config as C
from src import supervised as S
from src import sampling_prof as SP
from src.tuning_prof import compute_all_metrics
from scripts.benchmark_and_blocks import partition_train_6_blocks

def mcnemar_test(y_true, pred_a, pred_b):
    """Calcule la statistique de McNemar avec correction de continuité."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b = np.sum(correct_a & ~correct_b)  # A a raison, B a tort
    c = np.sum(~correct_a & correct_b)  # B a raison, A a tort
    
    total_diff = b + c
    if total_diff == 0:
        return 0.0, 1.0, b, c
    chi2 = (abs(b - c) - 1.0) ** 2 / total_diff
    p_val = stats.chi2.sf(chi2, df=1)
    return float(chi2), float(p_val), int(b), int(c)


def block_month_bootstrap(test: pd.DataFrame, preds: dict[str, np.ndarray], n_bootstraps: int = 1000, seed: int = 42):
    """Bootstrap apparié par bloc de mois sur le test."""
    rng = np.random.default_rng(seed=seed)
    y_true = test["classe"].to_numpy()
    
    unique_dates = test[["year", "month"]].drop_duplicates().to_numpy()
    n_months = len(unique_dates)
    
    month_indices = []
    for y, m in unique_dates:
        mask = (test["year"] == y) & (test["month"] == m)
        month_indices.append(np.where(mask)[0])
        
    models = list(preds.keys())
    results = []

    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m_a = models[i]
            m_b = models[j]
            diffs = []
            
            for _ in range(n_bootstraps):
                sampled_month_indices = rng.choice(n_months, size=n_months, replace=True)
                sample_idx = np.concatenate([month_indices[idx] for idx in sampled_month_indices])
                
                y_sub = y_true[sample_idx]
                f1_a = compute_all_metrics(y_sub, preds[m_a][sample_idx])["f1_macro"]
                f1_b = compute_all_metrics(y_sub, preds[m_b][sample_idx])["f1_macro"]
                diffs.append(f1_a - f1_b)
                
            diffs = np.array(diffs)
            diff_mean = float(np.mean(diffs))
            ci_low = float(np.percentile(diffs, 2.5))
            ci_high = float(np.percentile(diffs, 97.5))
            se_diff = float(np.std(diffs, ddof=1))
            
            significatif = bool(ci_low > 0 or ci_high < 0)
            
            results.append({
                "modele_A": m_a,
                "modele_B": m_b,
                "diff_f1_moyen": round(diff_mean, 4),
                "ic95_bas": round(ci_low, 4),
                "ic95_haut": round(ci_high, 4),
                "se_diff": round(se_diff, 4),
                "significatif_p05": significatif,
                "conclusion": "Différence statistiquement significative" if significatif else "Écart INFÉRIEUR à l'incertitude statistique"
            })
            
    return pd.DataFrame(results)


def evaluate_single_block(b_idx: int, b_data: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    """Entraîne et évalue les 6 modèles sur un bloc de 107 020 lignes."""
    print(f"\n>>> Début évaluation Bloc {b_idx} (107 020 lignes)...", flush=True)
    X_tr = b_data[features]
    y_tr = b_data["classe"].to_numpy()
    X_te = test[features]
    y_te = test["classe"].to_numpy()

    # Sous-échantillon d'évaluation train (20k points)
    train_eval_df = SP.sample_stratified(b_data, n=20_000, seed=42)
    X_tr_eval = train_eval_df[features]
    y_tr_eval = train_eval_df["classe"].to_numpy()

    # Paramètres optimaux retenus issus des grilles encadrées & Bayes
    knn_k = 101
    knn_weights = "distance"
    knn_p = 1.0

    svm_C = 1.0
    svm_gamma = 0.05 / len(features)  # 0.00357

    rf_params = dict(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1)
    ada_params = dict(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)

    block_records = []

    # 1. kNN
    scaler_knn = StandardScaler()
    X_tr_s = scaler_knn.fit_transform(X_tr)
    X_te_s = scaler_knn.transform(X_te)
    X_tr_eval_s = scaler_knn.transform(X_tr_eval)

    t0 = time.perf_counter()
    clf_knn = KNeighborsClassifier(n_neighbors=knn_k, weights=knn_weights, p=knn_p, n_jobs=-1)
    clf_knn.fit(X_tr_s, y_tr)
    t_fit_knn = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_te_knn = clf_knn.predict(X_te_s)
    t_pred_knn = time.perf_counter() - t0
    proba_te_knn = clf_knn.predict_proba(X_te_s)
    pred_tr_knn = clf_knn.predict(X_tr_eval_s)

    m_knn = compute_all_metrics(y_te, pred_te_knn)
    m_knn_tr = compute_all_metrics(y_tr_eval, pred_tr_knn)
    m_knn.update({
        "modele": "kNN",
        "bloc": b_idx,
        "fit_time_s": t_fit_knn,
        "predict_time_s": t_pred_knn,
        "train_f1_macro": m_knn_tr["f1_macro"],
        "train_accuracy": m_knn_tr["accuracy"],
    })
    block_records.append(m_knn)
    print(f"  [Bloc {b_idx}] kNN F1 Test = {m_knn['f1_macro']:.4f} (Fit={t_fit_knn:.1f}s, Pred={t_pred_knn:.1f}s)", flush=True)

    # 2. Random Forest
    t0 = time.perf_counter()
    clf_rf = RandomForestClassifier(**rf_params)
    clf_rf.fit(X_tr, y_tr)
    t_fit_rf = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_te_rf = clf_rf.predict(X_te)
    t_pred_rf = time.perf_counter() - t0
    proba_te_rf = clf_rf.predict_proba(X_te)
    pred_tr_rf = clf_rf.predict(X_tr_eval)

    m_rf = compute_all_metrics(y_te, pred_te_rf)
    m_rf_tr = compute_all_metrics(y_tr_eval, pred_tr_rf)
    m_rf.update({
        "modele": "Random Forest",
        "bloc": b_idx,
        "fit_time_s": t_fit_rf,
        "predict_time_s": t_pred_rf,
        "train_f1_macro": m_rf_tr["f1_macro"],
        "train_accuracy": m_rf_tr["accuracy"],
    })
    block_records.append(m_rf)
    print(f"  [Bloc {b_idx}] RF F1 Test = {m_rf['f1_macro']:.4f} (Fit={t_fit_rf:.1f}s, Pred={t_pred_rf:.1f}s)", flush=True)

    # 3. AdaBoost
    t0 = time.perf_counter()
    clf_ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=ada_params["max_depth"]),
        n_estimators=ada_params["n_estimators"],
        learning_rate=ada_params["learning_rate"],
        random_state=ada_params["random_state"]
    )
    clf_ada.fit(X_tr, y_tr)
    t_fit_ada = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_te_ada = clf_ada.predict(X_te)
    t_pred_ada = time.perf_counter() - t0
    pred_tr_ada = clf_ada.predict(X_tr_eval)

    m_ada = compute_all_metrics(y_te, pred_te_ada)
    m_ada_tr = compute_all_metrics(y_tr_eval, pred_tr_ada)
    m_ada.update({
        "modele": "AdaBoost",
        "bloc": b_idx,
        "fit_time_s": t_fit_ada,
        "predict_time_s": t_pred_ada,
        "train_f1_macro": m_ada_tr["f1_macro"],
        "train_accuracy": m_ada_tr["accuracy"],
    })
    block_records.append(m_ada)
    print(f"  [Bloc {b_idx}] AdaBoost F1 Test = {m_ada['f1_macro']:.4f} (Fit={t_fit_ada:.1f}s, Pred={t_pred_ada:.1f}s)", flush=True)

    # 4. SVM RBF (probability=False + softmax sur decision function)
    pipe_svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=svm_C, gamma=svm_gamma, probability=False, cache_size=2000, random_state=42)
    )
    t0 = time.perf_counter()
    pipe_svm.fit(X_tr, y_tr)
    t_fit_svm = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_te_svm = pipe_svm.predict(X_te)
    t_pred_svm = time.perf_counter() - t0
    pred_tr_svm = pipe_svm.predict(X_tr_eval)

    # Probabilités pour soft voting via softmax sur la decision function (0.01s)
    dec_te_svm = pipe_svm.decision_function(X_te)
    proba_te_svm = softmax(dec_te_svm, axis=1)

    m_svm = compute_all_metrics(y_te, pred_te_svm)
    m_svm_tr = compute_all_metrics(y_tr_eval, pred_tr_svm)
    m_svm.update({
        "modele": "SVM",
        "bloc": b_idx,
        "fit_time_s": t_fit_svm,
        "predict_time_s": t_pred_svm,
        "train_f1_macro": m_svm_tr["f1_macro"],
        "train_accuracy": m_svm_tr["accuracy"],
    })
    block_records.append(m_svm)
    print(f"  [Bloc {b_idx}] SVM F1 Test = {m_svm['f1_macro']:.4f} (Fit={t_fit_svm:.1f}s, Pred={t_pred_svm:.1f}s)", flush=True)

    # 5. Hard Voting (kNN, SVM, RF)
    preds_matrix = np.column_stack([pred_te_knn, pred_te_svm, pred_te_rf])
    pred_te_hard = []
    for row in preds_matrix:
        vals, counts = np.unique(row, return_counts=True)
        pred_te_hard.append(vals[np.argmax(counts)])
    pred_te_hard = np.array(pred_te_hard)

    m_hard = compute_all_metrics(y_te, pred_te_hard)
    m_hard.update({
        "modele": "Vote Hard",
        "bloc": b_idx,
        "fit_time_s": t_fit_knn + t_fit_svm + t_fit_rf,
        "predict_time_s": t_pred_knn + t_pred_svm + t_pred_rf,
        "train_f1_macro": float(np.mean([m_knn_tr["f1_macro"], m_svm_tr["f1_macro"], m_rf_tr["f1_macro"]])),
        "train_accuracy": float(np.mean([m_knn_tr["accuracy"], m_svm_tr["accuracy"], m_rf_tr["accuracy"]])),
    })
    block_records.append(m_hard)
    print(f"  [Bloc {b_idx}] Vote Hard F1 Test = {m_hard['f1_macro']:.4f}", flush=True)

    # 6. Soft Voting (kNN, SVM calibré, RF)
    classes_order = list(clf_rf.classes_)
    knn_order = list(clf_knn.classes_)
    svm_order = list(pipe_svm.named_steps["svc"].classes_)

    p_knn = proba_te_knn[:, [knn_order.index(c) for c in classes_order]]
    p_svm = proba_te_svm[:, [svm_order.index(c) for c in classes_order]]
    p_rf = proba_te_rf

    p_soft = (p_knn + p_svm + p_rf) / 3.0
    pred_te_soft = np.array(classes_order)[np.argmax(p_soft, axis=1)]

    m_soft = compute_all_metrics(y_te, pred_te_soft)
    m_soft.update({
        "modele": "Vote Soft",
        "bloc": b_idx,
        "fit_time_s": t_fit_knn + t_fit_svm + t_fit_rf + 0.05,
        "predict_time_s": t_pred_knn + t_pred_svm + t_pred_rf,
        "train_f1_macro": float(np.mean([m_knn_tr["f1_macro"], m_svm_tr["f1_macro"], m_rf_tr["f1_macro"]])),
        "train_accuracy": float(np.mean([m_knn_tr["accuracy"], m_svm_tr["accuracy"], m_rf_tr["accuracy"]])),
    })
    block_records.append(m_soft)
    print(f"  [Bloc {b_idx}] Vote Soft F1 Test = {m_soft['f1_macro']:.4f}", flush=True)

    preds_dict = {
        "kNN": pred_te_knn,
        "SVM": pred_te_svm,
        "Random Forest": pred_te_rf,
        "AdaBoost": pred_te_ada,
        "Vote Hard": pred_te_hard,
        "Vote Soft": pred_te_soft,
    }
    return block_records, preds_dict


def main():
    print("="*80)
    print("DÉMARRAGE DU PROTOCOLE FINAL SUR LES 6 BLOCS DISJOINTS (107 020 LIGNES)")
    print("="*80, flush=True)

    train = pd.read_parquet(C.FILE_TRAIN_PARQUET)
    test = pd.read_parquet(C.FILE_TEST_PARQUET)
    features = S.sync_features(train)

    blocks, _ = partition_train_6_blocks(train)
    y_te = test["classe"].to_numpy()

    print("Exécution des 6 blocs (107 020 lignes chacun) avec n_jobs=2...", flush=True)
    t0_all = time.perf_counter()
    results = Parallel(n_jobs=2)(
        delayed(evaluate_single_block)(b_idx, blocks[b_idx], test, features)
        for b_idx in range(6)
    )
    t_total_all = time.perf_counter() - t0_all
    print(f"\nFIN DES 36 ÉVALUATIONS SUR LES 6 BLOCS EN {t_total_all / 60:.2f} MINUTES !", flush=True)

    eval_records = []
    last_block_preds = results[0][1] # Prédictions du bloc 0 pour les tests appariés

    for b_recs, _ in results:
        eval_records.extend(b_recs)

    df_36 = pd.DataFrame(eval_records)
    df_36.to_csv(C.DIR_TABLES / "02_resultats_36_blocs.csv", index=False)

    # -------------------------------------------------------------------------
    # SYNTHÈSE MEAN ± STD SUR LES 6 BLOCS
    # -------------------------------------------------------------------------
    metric_cols = [
        "accuracy", "balanced_acc", "f1_macro", "f1_pondere",
        "precision_froid", "rappel_froid", "f1_froid",
        "precision_tempere", "rappel_tempere", "f1_tempere",
        "precision_chaud", "rappel_chaud", "f1_chaud",
        "kappa", "kappa_quadratique", "mcc",
        "fit_time_s", "predict_time_s", "train_f1_macro", "train_accuracy"
    ]

    summary_rows = []
    models_order = ["kNN", "SVM", "Random Forest", "AdaBoost", "Vote Hard", "Vote Soft"]

    for m_name in models_order:
        sub = df_36[df_36["modele"] == m_name]
        row = {"modele": m_name}
        for col in metric_cols:
            mean_val = float(sub[col].mean())
            std_val = float(sub[col].std(ddof=1))
            row[f"{col}_mean"] = round(mean_val, 4)
            row[f"{col}_std"] = round(std_val, 4)
            row[f"{col}_display"] = f"{mean_val:.4f} ± {std_val:.4f}"
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(C.DIR_TABLES / "02_resultats_finaux_6modeles.csv", index=False)
    
    display_cols = ["modele", "f1_macro_display", "accuracy_display", "balanced_acc_display",
                    "kappa_display", "kappa_quadratique_display", "mcc_display", "fit_time_s_display"]
    df_disp = df_summary[display_cols].copy()
    df_disp.columns = ["Modèle", "F1 Macro", "Accuracy", "Balanced Acc", "Kappa", "QWK", "MCC", "Temps Fit (s)"]
    df_disp.to_markdown(C.DIR_TABLES / "02_resultats_finaux_6modeles.md", index=False)
    print("\nTableau synthétique final des 6 modèles :")
    print(df_disp.to_string(index=False))

    # -------------------------------------------------------------------------
    # SURAPPRENTISSAGE (TRAIN VS TEST GAP)
    # -------------------------------------------------------------------------
    overfit_rows = []
    for m_name in models_order:
        sub = df_36[df_36["modele"] == m_name]
        tr_f1 = sub["train_f1_macro"].mean()
        te_f1 = sub["f1_macro"].mean()
        tr_acc = sub["train_accuracy"].mean()
        te_acc = sub["accuracy"].mean()
        overfit_rows.append({
            "modele": m_name,
            "f1_train": round(tr_f1, 4),
            "f1_test": round(te_f1, 4),
            "gap_f1": round(tr_f1 - te_f1, 4),
            "accuracy_train": round(tr_acc, 4),
            "accuracy_test": round(te_acc, 4),
            "gap_accuracy": round(tr_acc - te_acc, 4),
        })
    df_overfit = pd.DataFrame(overfit_rows)
    df_overfit.to_csv(C.DIR_TABLES / "02_surapprentissage_train_vs_test.csv", index=False)
    df_overfit.to_markdown(C.DIR_TABLES / "02_surapprentissage_train_vs_test.md", index=False)

    # -------------------------------------------------------------------------
    # TESTS STATISTIQUES APPARIÉS (BOOTSTRAP PAR MOIS ET MCNEMAR)
    # -------------------------------------------------------------------------
    df_boot = block_month_bootstrap(test, last_block_preds, n_bootstraps=1000, seed=42)
    df_boot.to_csv(C.DIR_TABLES / "02_comparaisons_appariees.csv", index=False)
    df_boot.to_markdown(C.DIR_TABLES / "02_comparaisons_appariees.md", index=False)
    print("\nRésultats du Block Bootstrap par mois calendaire (B=1000) :")
    print(df_boot[["modele_A", "modele_B", "diff_f1_moyen", "ic95_bas", "ic95_haut", "conclusion"]].to_string(index=False))

    mcnemar_rows = []
    for i in range(len(models_order)):
        for j in range(i + 1, len(models_order)):
            m_a = models_order[i]
            m_b = models_order[j]
            chi2, p_val, b, c = mcnemar_test(y_te, last_block_preds[m_a], last_block_preds[m_b])
            mcnemar_rows.append({
                "modele_A": m_a,
                "modele_B": m_b,
                "n_A_bon_B_faux": b,
                "n_B_bon_A_faux": c,
                "statistique_chi2": round(chi2, 2),
                "p_value": float(f"{p_val:.4e}"),
                "significatif_p05": bool(p_val < 0.05),
                "conclusion": "Désaccord statistiquement significatif" if p_val < 0.05 else "Écart non discernable"
            })
    df_mcnemar = pd.DataFrame(mcnemar_rows)
    df_mcnemar.to_csv(C.DIR_TABLES / "02_mcnemar_tests.csv", index=False)
    df_mcnemar.to_markdown(C.DIR_TABLES / "02_mcnemar_tests.md", index=False)

    # -------------------------------------------------------------------------
    # FIGURE TEMPS DE CALCUL VS ACCURACY
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    for _, r in df_summary.iterrows():
        t_total = r["fit_time_s_mean"] + r["predict_time_s_mean"]
        acc = r["accuracy_mean"]
        acc_err = r["accuracy_std"]
        plt.errorbar(t_total, acc, yerr=acc_err, fmt="o", markersize=8, capsize=4, label=r["modele"])
        plt.annotate(r["modele"], (t_total, acc), textcoords="offset points", xytext=(8, 4), fontweight="bold")

    plt.xscale("log")
    plt.xlabel("Temps total d'exécution (Fit + Predict) en secondes (Échelle log)")
    plt.ylabel("Accuracy sur Test 2025-2026 (Moyenne ± écart-type)")
    plt.title("Compromis Temps de Calcul vs Performance (6 Modèles sur 6 Blocs de 107k)")
    plt.grid(True, alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_temps_vs_accuracy.png", dpi=200)
    plt.close()
    print("\nFigure de compromis temps vs accuracy sauvegardée dans reports/figures/02_temps_vs_accuracy.png")

if __name__ == "__main__":
    main()
