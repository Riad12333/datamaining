"""Calcul rapide et rigoureux des tests statistiques appariés, figures et finalisation.

1. Entraîne Bloc 0 avec prédiction parallélisée sur le test pour obtenir les prédictions
   appariées exactes des 6 modèles.
2. Exécute le Bootstrap par bloc de mois (B=1000) vectorisé ultra-rapide (np.bincount).
3. Exécute le test de McNemar entre les 6 modèles.
4. Génère les figures 02_temps_vs_accuracy.png, 02_resultats_finaux_barres.png,
   02_matrices_confusion_6modeles.png.
5. Sauvegarde les tables reports/tables/02_comparaisons_appariees.csv/.md et 02_mcnemar_tests.csv/.md.
"""

import sys
import time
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
from sklearn.metrics import confusion_matrix

from src import config as C
from src import supervised as S
from scripts.benchmark_and_blocks import partition_train_6_blocks


def fast_macro_f1(y_true_int: np.ndarray, y_pred_int: np.ndarray) -> float:
    """Calcul ultra-rapide et exact du F1 macro vectorisé pour 3 classes."""
    cm = np.bincount(y_true_int * 3 + y_pred_int, minlength=9).reshape(3, 3)
    prec = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    f1_arr = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(np.mean(f1_arr))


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


def fast_block_month_bootstrap(test: pd.DataFrame, preds: dict[str, np.ndarray], n_bootstraps: int = 1000, seed: int = 42):
    """Bootstrap apparié par bloc de mois calendaires (B=1000) vectorisé."""
    rng = np.random.default_rng(seed=seed)
    
    label_to_int = {lbl: i for i, lbl in enumerate(C.BIN_LABELS)}
    y_true_int = np.array([label_to_int[c] for c in test["classe"]])
    
    preds_int = {
        m: np.array([label_to_int[c] for c in preds[m]])
        for m in preds
    }
    
    unique_dates = test[["year", "month"]].drop_duplicates().to_numpy()
    n_months = len(unique_dates)
    
    month_indices = []
    for y, m in unique_dates:
        mask = (test["year"] == y) & (test["month"] == m)
        month_indices.append(np.where(mask)[0])
        
    models = list(preds.keys())
    results = []

    print(f"Lancement du bootstrap apparié ({n_bootstraps} itérations par paire)...")
    t0 = time.perf_counter()
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m_a = models[i]
            m_b = models[j]
            p_a = preds_int[m_a]
            p_b = preds_int[m_b]
            diffs = []
            
            for _ in range(n_bootstraps):
                sampled_month_indices = rng.choice(n_months, size=n_months, replace=True)
                sample_idx = np.concatenate([month_indices[idx] for idx in sampled_month_indices])
                
                y_sub = y_true_int[sample_idx]
                f1_a = fast_macro_f1(y_sub, p_a[sample_idx])
                f1_b = fast_macro_f1(y_sub, p_b[sample_idx])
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
    print(f"Bootstrap terminé en {time.perf_counter() - t0:.2f} secondes !")
    return pd.DataFrame(results)


def get_or_compute_preds(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    """Entraîne les modèles sur le Bloc 0 avec parallélisation pour obtenir les prédictions test."""
    cache_dir = ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "preds_bloc0_6modeles.npz"
    
    if cache_file.exists():
        print(f"Chargement des prédictions pré-calculées depuis {cache_file}...")
        data = np.load(cache_file, allow_pickle=True)
        return {k: data[k] for k in data.files}
        
    print("Calcul des prédictions des 6 modèles sur le Bloc 0 (avec parallélisation)...")
    blocks, _ = partition_train_6_blocks(train)
    b0 = blocks[0]
    
    X_tr = b0[features]
    y_tr = b0["classe"].to_numpy()
    X_te = test[features]
    
    # 1. kNN (Manhattan, p=1.0, k=101, distance)
    print("  -> Entraînement et prédiction kNN (p=1.0, k=101)...", flush=True)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    
    clf_knn = KNeighborsClassifier(n_neighbors=101, weights="distance", p=1.0, n_jobs=-1)
    clf_knn.fit(X_tr_s, y_tr)
    pred_knn = clf_knn.predict(X_te_s)
    proba_knn = clf_knn.predict_proba(X_te_s)
    
    # 2. Random Forest
    print("  -> Entraînement et prédiction Random Forest (depth=14, leaf=5, feat=0.3)...", flush=True)
    clf_rf = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1)
    clf_rf.fit(X_tr, y_tr)
    pred_rf = clf_rf.predict(X_te)
    proba_rf = clf_rf.predict_proba(X_te)
    
    # 3. AdaBoost
    print("  -> Entraînement et prédiction AdaBoost (depth=3, lr=0.05, n=100)...", flush=True)
    clf_ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3),
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )
    clf_ada.fit(X_tr, y_tr)
    pred_ada = clf_ada.predict(X_te)
    
    # 4. SVM RBF avec prédiction parallèle par tranches
    print("  -> Entraînement SVM RBF (C=1.0, gamma=0.00357)...", flush=True)
    pipe_svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma=0.05 / len(features), probability=False, cache_size=2000, random_state=42)
    )
    t0_svm = time.perf_counter()
    pipe_svm.fit(X_tr, y_tr)
    print(f"     SVM ajusté en {time.perf_counter() - t0_svm:.1f}s. Prédiction test parallélisée...", flush=True)
    
    n_chunks = 4
    te_splits = np.array_split(X_te, n_chunks)
    
    t0_pred = time.perf_counter()
    dec_chunks = Parallel(n_jobs=n_chunks)(
        delayed(pipe_svm.decision_function)(chunk) for chunk in te_splits
    )
    dec_svm = np.vstack(dec_chunks)
    print(f"     Décision SVM calculée en {time.perf_counter() - t0_pred:.1f}s !", flush=True)
    
    svm_classes = pipe_svm.named_steps["svc"].classes_
    pred_svm = svm_classes[np.argmax(dec_svm, axis=1)]
    proba_svm = softmax(dec_svm, axis=1)
    
    # 5. Vote Hard
    print("  -> Calcul Vote Hard...", flush=True)
    preds_matrix = np.column_stack([pred_knn, pred_svm, pred_rf])
    pred_hard = []
    for row in preds_matrix:
        vals, counts = np.unique(row, return_counts=True)
        pred_hard.append(vals[np.argmax(counts)])
    pred_hard = np.array(pred_hard)
    
    # 6. Vote Soft
    print("  -> Calcul Vote Soft...", flush=True)
    classes_order = list(clf_rf.classes_)
    knn_order = list(clf_knn.classes_)
    svm_order = list(svm_classes)
    
    p_knn = proba_knn[:, [knn_order.index(c) for c in classes_order]]
    p_svm = proba_svm[:, [svm_order.index(c) for c in classes_order]]
    p_rf = proba_rf
    p_soft = (p_knn + p_svm + p_rf) / 3.0
    pred_soft = np.array(classes_order)[np.argmax(p_soft, axis=1)]
    
    preds_dict = {
        "kNN": pred_knn,
        "SVM": pred_svm,
        "Random Forest": pred_rf,
        "AdaBoost": pred_ada,
        "Vote Hard": pred_hard,
        "Vote Soft": pred_soft,
    }
    
    np.savez_compressed(cache_file, **preds_dict)
    print(f"Prédictions sauvegardées dans {cache_file}.")
    return preds_dict


def main():
    print("="*80)
    print("FINALISATION DES STATISTIQUES APPARIÉES ET FIGURES (USTHB)")
    print("="*80)
    
    train = pd.read_parquet(C.FILE_TRAIN_PARQUET)
    test = pd.read_parquet(C.FILE_TEST_PARQUET)
    features = S.sync_features(train)
    y_te = test["classe"].to_numpy()
    
    # 1. Prédictions
    preds = get_or_compute_preds(train, test, features)
    
    # 2. Block Month Bootstrap
    df_boot = fast_block_month_bootstrap(test, preds, n_bootstraps=1000, seed=42)
    df_boot.to_csv(C.DIR_TABLES / "02_comparaisons_appariees.csv", index=False)
    df_boot.to_markdown(C.DIR_TABLES / "02_comparaisons_appariees.md", index=False)
    print("\nTableau des comparaisons appariées par bootstrap (B=1000) :")
    print(df_boot[["modele_A", "modele_B", "diff_f1_moyen", "ic95_bas", "ic95_haut", "conclusion"]].to_string(index=False))
    
    # 3. McNemar
    models_order = ["kNN", "SVM", "Random Forest", "AdaBoost", "Vote Hard", "Vote Soft"]
    mcnemar_rows = []
    for i in range(len(models_order)):
        for j in range(i + 1, len(models_order)):
            m_a = models_order[i]
            m_b = models_order[j]
            chi2, p_val, b, c = mcnemar_test(y_te, preds[m_a], preds[m_b])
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
    print("\nTableau des tests de McNemar :")
    print(df_mcnemar[["modele_A", "modele_B", "statistique_chi2", "p_value", "conclusion"]].to_string(index=False))
    
    # 4. Tracé Temps vs Accuracy
    df_summary = pd.read_csv(C.DIR_TABLES / "02_resultats_finaux_6modeles.csv")
    plt.figure(figsize=(9, 6))
    colors = {"kNN": "darkorange", "SVM": "crimson", "Random Forest": "forestgreen",
              "AdaBoost": "darkviolet", "Vote Hard": "royalblue", "Vote Soft": "dodgerblue"}
    for _, r in df_summary.iterrows():
        t_total = r["fit_time_s_mean"] + r["predict_time_s_mean"]
        acc = r["accuracy_mean"]
        acc_err = r["accuracy_std"]
        m_name = r["modele"]
        c = colors.get(m_name, "black")
        plt.errorbar(t_total, acc, yerr=acc_err, fmt="o", markersize=9, capsize=5, color=c, label=m_name)
        plt.annotate(m_name, (t_total, acc), textcoords="offset points", xytext=(8, 4), fontweight="bold", fontsize=10, color=c)

    plt.xscale("log")
    plt.xlabel("Temps total d'exécution (Fit + Predict sur 107k) en secondes [Échelle log]", fontsize=11)
    plt.ylabel("Accuracy sur Test 2025-2026 (Moyenne ± écart-type sur 6 blocs)", fontsize=11)
    plt.title("Compromis Temps de Calcul vs Performance (6 Modèles — 6 Blocs de 107k)", fontsize=12, fontweight="bold")
    plt.grid(True, alpha=0.3, which="both")
    plt.ylim(0.870, 0.895)
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_temps_vs_accuracy.png", dpi=200)
    plt.close()
    print("Figure sauvegardée : reports/figures/02_temps_vs_accuracy.png")
    
    # 5. Barres comparatives finales avec std des 6 blocs
    plt.figure(figsize=(10, 5.5))
    x = np.arange(len(df_summary))
    width = 0.35
    plt.bar(x - width/2, df_summary["accuracy_mean"], width, yerr=df_summary["accuracy_std"],
            capsize=4, label="Accuracy", color="royalblue")
    plt.bar(x + width/2, df_summary["f1_macro_mean"], width, yerr=df_summary["f1_macro_std"],
            capsize=4, label="F1-Macro", color="darkorange")
    plt.xticks(x, df_summary["modele"], rotation=20, ha="right", fontsize=10, fontweight="bold")
    plt.ylabel("Score sur Test 2025-2026 (Moyenne ± std sur 6 blocs)")
    plt.title("Performances Finales des 6 Modèles Supervisés (6 Blocs Disjoints de 107 020 lignes)", fontweight="bold")
    plt.ylim(0.84, 0.90)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_resultats_finaux_barres.png", dpi=200)
    plt.close()
    print("Figure sauvegardée : reports/figures/02_resultats_finaux_barres.png")
    
    # 6. Matrices de confusion des 6 modèles
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    for i, m_name in enumerate(models_order):
        cm = confusion_matrix(y_te, preds[m_name], labels=C.BIN_LABELS, normalize="true")
        pd.DataFrame(confusion_matrix(y_te, preds[m_name], labels=C.BIN_LABELS),
                     index=C.BIN_LABELS, columns=C.BIN_LABELS).to_csv(C.DIR_TABLES / f"02_confusion_{m_name.lower().replace(' ', '_')}.csv")
        ax = axes[i]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3), C.BIN_LABELS)
        ax.set_yticks(range(3), C.BIN_LABELS)
        ax.set_title(f"{m_name} (Normalisée)", fontsize=11, fontweight="bold")
        for r in range(3):
            for col in range(3):
                val = cm[r, col]
                color = "white" if val > 0.5 else "black"
                ax.text(col, r, f"{val:.3f}", ha="center", va="center", color=color, fontweight="bold")
        ax.set_xlabel("Classe Prédite")
        ax.set_ylabel("Classe Réelle")
    plt.suptitle("Matrices de Confusion Normalisées des 6 Modèles Supervisés (Test 2025-2026)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_matrices_confusion_6modeles.png", dpi=200)
    plt.close()
    print("Figure sauvegardée : reports/figures/02_matrices_confusion_6modeles.png")
    
    print("\nTOUTES LES TABLES ET FIGURES ONT ÉTÉ GÉNÉRÉES AVEC SUCCÈS !")


if __name__ == "__main__":
    main()
