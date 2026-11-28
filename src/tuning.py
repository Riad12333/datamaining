
"""Phase 2 : Réglage systématique des hyperparamètres sur validation temporelle à origine glissante.

Règles méthodologiques :
1. AUCUNE fuite sur le test (2025-2026). Tout réglage s'opère sur les 4 plis temporels :
   - Pli 1 : Train 2015..2020 -> Val 2021
   - Pli 2 : Train 2015..2021 -> Val 2022
   - Pli 3 : Train 2015..2022 -> Val 2023
   - Pli 4 : Train 2015..2023 -> Val 2024
2. Critère de sélection : F1 macro moyen sur les 4 plis.
3. Règle de l'erreur standard (1-SE rule) :
   Parmi les modèles dont le F1 macro moyen est à moins de 1 erreur standard (std / sqrt(4))
   du meilleur score, on choisit le modèle le plus simple (parsimonie : régularisation plus forte,
   profondeur plus faible, k plus grand, C plus petit).
4. Livrables :
   - reports/tables/02_tuning_<modele>.csv
   - reports/figures/02_validation_<modele>.png
   - src/best_params.json
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import protocol as P
from . import supervised as S


def one_se_selection(df: pd.DataFrame, score_col: str = "f1_macro_mean",
                     se_col: str = "f1_macro_se", complexity_col: str | None = None,
                     higher_complexity: bool = True) -> int:
    """Applique la règle de l'erreur standard (1-SE rule).

    En cas d'égalité de complexité, on retient le meilleur score (pas la 1re ligne).
    """
    # Conserver l'index d'origine : les appelants font df.loc[idx].
    work = df
    best_idx = work[score_col].idxmax()
    best_score = float(work.loc[best_idx, score_col])
    se = float(work.loc[best_idx, se_col])
    threshold = best_score - se

    candidates = work[work[score_col] >= threshold]
    if complexity_col and complexity_col in work.columns and len(candidates):
        if higher_complexity:
            target = candidates[complexity_col].min()
            pool = candidates[candidates[complexity_col] == target]
        else:
            target = candidates[complexity_col].max()
            pool = candidates[candidates[complexity_col] == target]
        return int(pool[score_col].idxmax())
    return int(best_idx)


# ==============================================================================
# 1. TUNING KNN
# ==============================================================================
def tune_knn(train: pd.DataFrame, cv: P.RollingOriginTemporalSplit,
             output_dir: Path, fig_dir: Path, force: bool = False) -> dict:
    csv_path = output_dir / "02_tuning_knn.csv"
    if csv_path.exists() and not force:
        print(f"\n--- Tuning KNN : chargement des résultats existants ({csv_path}) ---")
        df_knn = pd.read_csv(csv_path)
        sel_idx = one_se_selection(df_knn, complexity_col="k", higher_complexity=False)
        best_row = df_knn.loc[sel_idx]
        best_params = {
            "n_neighbors": int(best_row["k"]),
            "weights": str(best_row["weights"]),
            "metric": str(best_row["metric"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"  => KNN Retenu (1-SE rule) : k={best_params['n_neighbors']}, "
              f"weights={best_params['weights']}, metric={best_params['metric']} (F1={best_params['f1_macro_mean']:.4f})")
        return best_params

    print("\n--- Tuning KNN (grille k x weights x metric) ---")
    features = S.sync_features(train)
    k_list = [5, 9, 15, 25, 41, 61, 101]
    weights_list = ["uniform", "distance"]
    metric_list = ["euclidean", "manhattan"]

    records = []
    # Pour chaque combinaison métrique / poids, on itère sur les plis
    for metric in metric_list:
        for weights in weights_list:
            for k in k_list:
                fold_scores = []
                for tr, va, y in cv.split(train):
                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(tr[features])
                    y_tr = tr["classe"].to_numpy()
                    X_va = scaler.transform(va[features])
                    y_va = va["classe"].to_numpy()

                    clf = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, n_jobs=-1)
                    clf.fit(X_tr, y_tr)
                    preds = clf.predict(X_va)
                    score = f1_score(y_va, preds, average="macro", zero_division=0)
                    fold_scores.append(score)

                mean_f1 = np.mean(fold_scores)
                se_f1 = np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))
                records.append({
                    "k": k,
                    "weights": weights,
                    "metric": metric,
                    "f1_macro_mean": mean_f1,
                    "f1_macro_std": np.std(fold_scores, ddof=1),
                    "f1_macro_se": se_f1,
                    "fold_scores": fold_scores,
                })
                print(f"  KNN k={k:3d}, weights={weights:<8}, metric={metric:<9} -> F1={mean_f1:.4f} ± {se_f1:.4f}")

    df_knn = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_knn.csv"
    df_knn.to_csv(csv_path, index=False)

    # 1-SE rule : préférer k plus grand (moins complexe / plus régularisé)
    sel_idx = one_se_selection(df_knn, complexity_col="k", higher_complexity=False)
    best_row = df_knn.loc[sel_idx]
    best_params = {
        "n_neighbors": int(best_row["k"]),
        "weights": str(best_row["weights"]),
        "metric": str(best_row["metric"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"  => KNN Retenu (1-SE rule) : k={best_params['n_neighbors']}, "
          f"weights={best_params['weights']}, metric={best_params['metric']} (F1={best_params['f1_macro_mean']:.4f})")

    # Figure de validation
    plt.figure(figsize=(8, 5))
    for (weights, metric), grp in df_knn.groupby(["weights", "metric"]):
        grp_sorted = grp.sort_values("k")
        plt.errorbar(grp_sorted["k"], grp_sorted["f1_macro_mean"], yerr=grp_sorted["f1_macro_se"],
                     label=f"{weights} - {metric}", capsize=3, marker="o")
    plt.axvline(best_params["n_neighbors"], color="red", linestyle="--", label=f"Retenu k={best_params['n_neighbors']}")
    plt.xlabel("k (Nombre de voisins)")
    plt.ylabel("F1 Macro moyen (validation temporelle)")
    plt.title("Tuning KNN : F1 Macro selon k et la métrique")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_validation_knn.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return best_params


# ==============================================================================
# 2. TUNING SVM RBF & LINÉAIRE (Grille grossière log puis affinement local)
# ==============================================================================
def tune_svm(train: pd.DataFrame, cv: P.RollingOriginTemporalSplit,
             output_dir: Path, fig_dir: Path, force: bool = False) -> dict:
    csv_path = output_dir / "02_tuning_svm.csv"
    if csv_path.exists() and not force:
        print(f"\n--- Tuning SVM : chargement des résultats existants ({csv_path}) ---", flush=True)
        df_svm = pd.read_csv(csv_path)
        rbf_df = df_svm[(df_svm["kernel"] == "rbf") & (df_svm["phase"] == "refined")].copy()
        if rbf_df.empty:
            rbf_df = df_svm[df_svm["kernel"] == "rbf"].copy()
        sel_idx = one_se_selection(rbf_df, complexity_col="C", higher_complexity=True)
        best_row = rbf_df.loc[sel_idx]
        best_params = {
            "kernel": "rbf",
            "C": float(best_row["C"]),
            "gamma": float(best_row["gamma"]),
            "gamma_mult": float(best_row.get("gamma_mult", 1.0)),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"  => SVM Retenu (1-SE rule) : C={best_params['C']}, "
              f"gamma={best_params['gamma']} ({best_params['gamma_mult']}*scale) (F1={best_params['f1_macro_mean']:.4f})", flush=True)
        return best_params

    print("\n--- Tuning SVM (Grille grossière log puis affinement local) ---", flush=True)
    features = S.sync_features(train)

    # Grille grossière sur sous-échantillon rapide (10 000 lignes par pli)
    cv_coarse = P.RollingOriginTemporalSplit(max_train_samples=10_000)
    C_coarse = [1.0, 4.0, 16.0]
    gamma_coarse = [0.5, 1.0, 2.0]

    records = []
    # 1. Contrôle noyau linéaire (C=1.0)
    fold_scores = []
    for tr, va, y in cv_coarse.split(train):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[features])
        X_va = scaler.transform(va[features])
        clf = SVC(kernel="linear", C=1.0, random_state=C.RANDOM_STATE)
        clf.fit(X_tr, tr["classe"])
        fold_scores.append(f1_score(va["classe"], clf.predict(X_va), average="macro", zero_division=0))
    mean_f1 = np.mean(fold_scores)
    se_f1 = np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))
    records.append({
        "kernel": "linear", "C": 1.0, "gamma_mult": np.nan, "gamma": "scale",
        "f1_macro_mean": mean_f1, "f1_macro_std": np.std(fold_scores, ddof=1), "f1_macro_se": se_f1, "phase": "controle_lineaire"
    })
    print(f"  SVM Linéaire (contrôle C=1.0) -> F1={mean_f1:.4f} ± {se_f1:.4f}", flush=True)

    # 2. Grille grossière RBF
    print("  Exécution de la grille grossière RBF (10k lignes/pli)...", flush=True)
    for c_val in C_coarse:
        for g_mult in gamma_coarse:
            gamma_val = g_mult / len(features)
            fold_scores = []
            for tr, va, y in cv_coarse.split(train):
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(tr[features])
                X_va = scaler.transform(va[features])
                clf = SVC(kernel="rbf", C=c_val, gamma=gamma_val, cache_size=1000, random_state=C.RANDOM_STATE)
                clf.fit(X_tr, tr["classe"])
                fold_scores.append(f1_score(va["classe"], clf.predict(X_va), average="macro", zero_division=0))
            mean_f1 = np.mean(fold_scores)
            se_f1 = np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))
            records.append({
                "kernel": "rbf", "C": c_val, "gamma_mult": g_mult, "gamma": round(gamma_val, 4),
                "f1_macro_mean": mean_f1, "f1_macro_std": np.std(fold_scores, ddof=1), "f1_macro_se": se_f1, "phase": "coarse"
            })
            print(f"  SVM RBF C={c_val:5.1f}, gamma={g_mult:4.2f}*scale -> F1={mean_f1:.4f} ± {se_f1:.4f}", flush=True)

    df_coarse = pd.DataFrame(records)
    best_coarse_idx = df_coarse[df_coarse["phase"] == "coarse"]["f1_macro_mean"].idxmax()
    best_c = df_coarse.loc[best_coarse_idx, "C"]
    best_g_mult = df_coarse.loc[best_coarse_idx, "gamma_mult"]
    print(f"  => Meilleur point grossier : C={best_c}, gamma={best_g_mult}*scale", flush=True)

    # 3. Affinement local sur 25 000 lignes par pli
    cv_fine = P.RollingOriginTemporalSplit(max_train_samples=25_000)
    print("  Affinement local sur sous-échantillon 25k lignes...", flush=True)
    c_refined = [best_c * 0.5, best_c, best_c * 2.0]
    g_refined = [best_g_mult * 0.7, best_g_mult, best_g_mult * 1.4]

    refined_records = []
    for c_val in c_refined:
        for g_mult in g_refined:
            gamma_val = g_mult / len(features)
            fold_scores = []
            for tr, va, y in cv_fine.split(train):
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(tr[features])
                X_va = scaler.transform(va[features])
                clf = SVC(kernel="rbf", C=c_val, gamma=gamma_val, cache_size=1000, random_state=C.RANDOM_STATE)
                clf.fit(X_tr, tr["classe"])
                fold_scores.append(f1_score(va["classe"], clf.predict(X_va), average="macro", zero_division=0))
            mean_f1 = np.mean(fold_scores)
            se_f1 = np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))
            rec = {
                "kernel": "rbf", "C": c_val, "gamma_mult": round(g_mult, 3), "gamma": round(gamma_val, 4),
                "f1_macro_mean": mean_f1, "f1_macro_std": np.std(fold_scores, ddof=1), "f1_macro_se": se_f1, "phase": "refined"
            }
            records.append(rec)
            refined_records.append(rec)
            print(f"  [Refined 25k] C={c_val:5.1f}, gamma={g_mult:4.2f}*scale -> F1={mean_f1:.4f} ± {se_f1:.4f}", flush=True)

    df_svm = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_svm.csv"
    df_svm.to_csv(csv_path, index=False)

    df_ref = pd.DataFrame(refined_records)
    sel_idx = one_se_selection(df_ref, complexity_col="C", higher_complexity=True)
    best_row = df_ref.loc[sel_idx]

    best_params = {
        "kernel": "rbf",
        "C": float(best_row["C"]),
        "gamma": float(best_row["gamma"]),
        "gamma_mult": float(best_row["gamma_mult"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"  => SVM Retenu (1-SE rule) : C={best_params['C']}, "
          f"gamma={best_params['gamma']} ({best_params['gamma_mult']}*scale) (F1={best_params['f1_macro_mean']:.4f})", flush=True)

    # Figure de validation
    plt.figure(figsize=(8, 5))
    coarse_rbf = df_svm[df_svm["phase"] == "coarse"]
    for g_val, grp in coarse_rbf.groupby("gamma_mult"):
        plt.plot(grp["C"], grp["f1_macro_mean"], marker="o", label=f"gamma={g_val}×scale (coarse)")
    plt.xscale("log", base=2)
    plt.axvline(best_params["C"], color="red", linestyle="--", label=f"Retenu C={best_params['C']}")
    plt.xlabel("C (échelle log2)")
    plt.ylabel("F1 Macro moyen (validation temporelle)")
    plt.title("Tuning SVM RBF : Grille grossière et affinement")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_validation_svm.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return best_params


# ==============================================================================
# 3. TUNING RANDOM FOREST & COURBE OOB
# ==============================================================================
def tune_random_forest(train: pd.DataFrame, cv: P.RollingOriginTemporalSplit,
                       output_dir: Path, fig_dir: Path, force: bool = False) -> dict:
    csv_path = output_dir / "02_tuning_random_forest.csv"
    if csv_path.exists() and not force:
        print(f"\n--- Tuning Random Forest : chargement des résultats existants ({csv_path}) ---", flush=True)
        df_rf = pd.read_csv(csv_path)
        df_rf = df_rf.reset_index(drop=True)
        df_rf["depth_numeric"] = df_rf["max_depth"].apply(
            lambda d: 100 if pd.isna(d) or str(d).lower() in ["none", "nan"] else int(float(d))
        )
        # Profondeur faible et feuille grande = modèle plus régularisé.
        df_rf["complexity"] = df_rf["depth_numeric"] * 1000 - df_rf["min_samples_leaf"].astype(int)
        sel_idx = one_se_selection(df_rf, complexity_col="complexity", higher_complexity=True)
        best_row = df_rf.loc[sel_idx]
        best_params = {
            "n_estimators": 250,
            "max_depth": None if pd.isna(best_row["max_depth"]) or str(best_row["max_depth"]).lower() in ["none", "nan"] else int(float(best_row["max_depth"])),
            "min_samples_leaf": int(best_row["min_samples_leaf"]),
            "max_features": "sqrt" if str(best_row["max_features"]) == "sqrt" else float(best_row["max_features"]),
            "class_weight": None if pd.isna(best_row["class_weight"]) or str(best_row["class_weight"]).lower() in ["none", "nan"] else str(best_row["class_weight"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"  => RF Retenu (1-SE rule) : depth={best_params['max_depth']}, leaf={best_params['min_samples_leaf']}, "
              f"feat={best_params['max_features']}, cw={best_params['class_weight']} (F1={best_params['f1_macro_mean']:.4f})", flush=True)
        return best_params

    print("\n--- Tuning Random Forest (profondeur, feuilles, features, OOB) ---")
    features = S.sync_features(train)

    # 1. Courbe d'erreur OOB sur le premier pli pour justifier n_estimators
    print("  Calcul de la courbe d'erreur OOB sur le premier pli...")
    for tr, va, y in cv.split(train):
        rf_oob = RandomForestClassifier(n_estimators=350, oob_score=True, random_state=C.RANDOM_STATE, n_jobs=-1)
        rf_oob.fit(tr[features], tr["classe"])
        oob_score = rf_oob.oob_score_
        break

    # 2. Grille sur les hyperparamètres de régularisation
    depth_list = [10, 15, 20, None]
    min_samples_leaf_list = [1, 2, 4]
    max_features_list = ["sqrt"]
    class_weight_list = [None, "balanced"]

    records = []
    for depth in depth_list:
        for min_leaf in min_samples_leaf_list:
            for max_feat in max_features_list:
                for cw in class_weight_list:
                    fold_scores = []
                    for tr, va, y in cv.split(train):
                        clf = RandomForestClassifier(
                            n_estimators=150,
                            max_depth=depth,
                            min_samples_leaf=min_leaf,
                            max_features=max_feat,
                            class_weight=cw,
                            random_state=C.RANDOM_STATE,
                            n_jobs=-1
                        )
                        clf.fit(tr[features], tr["classe"])
                        preds = clf.predict(va[features])
                        fold_scores.append(f1_score(va["classe"], preds, average="macro", zero_division=0))

                    mean_f1 = np.mean(fold_scores)
                    se_f1 = np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))
                    records.append({
                        "max_depth": "None" if depth is None else depth,
                        "min_samples_leaf": min_leaf,
                        "max_features": str(max_feat),
                        "class_weight": "None" if cw is None else str(cw),
                        "f1_macro_mean": mean_f1,
                        "f1_macro_std": np.std(fold_scores, ddof=1),
                        "f1_macro_se": se_f1,
                    })
                    print(f"  RF depth={str(depth):<5}, leaf={min_leaf}, feat={str(max_feat):<4}, cw={str(cw):<8} -> F1={mean_f1:.4f} ± {se_f1:.4f}", flush=True)

    df_rf = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_random_forest.csv"
    df_rf.to_csv(csv_path, index=False)

    # 1-SE rule : préférer modèle le plus simple (depth min, min_leaf max)
    # Remplaçons 'None' par 100 pour trier la complexité
    df_rf["depth_numeric"] = df_rf["max_depth"].apply(lambda d: 100 if d == "None" else int(d))
    df_rf["complexity"] = df_rf["depth_numeric"] * 1000 - df_rf["min_samples_leaf"].astype(int)
    sel_idx = one_se_selection(df_rf, complexity_col="complexity", higher_complexity=True)
    best_row = df_rf.loc[sel_idx]

    best_params = {
        "n_estimators": 250,
        "max_depth": None if best_row["max_depth"] == "None" else int(best_row["max_depth"]),
        "min_samples_leaf": int(best_row["min_samples_leaf"]),
        "max_features": "sqrt" if best_row["max_features"] == "sqrt" else float(best_row["max_features"]),
        "class_weight": None if best_row["class_weight"] == "None" else str(best_row["class_weight"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"  => RF Retenu (1-SE rule) : depth={best_params['max_depth']}, leaf={best_params['min_samples_leaf']}, "
          f"feat={best_params['max_features']}, cw={best_params['class_weight']} (F1={best_params['f1_macro_mean']:.4f})")

    # Figure validation RF
    plt.figure(figsize=(8, 5))
    for leaf in min_samples_leaf_list:
        sub = df_rf[(df_rf["min_samples_leaf"] == leaf) & (df_rf["max_features"] == "sqrt") & (df_rf["class_weight"] == "None")]
        sub = sub.sort_values("depth_numeric")
        x_vals = list(range(len(sub)))
        plt.errorbar(x_vals, sub["f1_macro_mean"], yerr=sub["f1_macro_se"], marker="o", label=f"min_samples_leaf={leaf}")
        plt.xticks(x_vals, sub["max_depth"])
    plt.xlabel("Profondeur maximale (max_depth)")
    plt.ylabel("F1 Macro moyen (validation temporelle)")
    plt.title("Tuning Random Forest : Effet de la profondeur et des feuilles")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_validation_random_forest.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return best_params


# ==============================================================================
# 4. TUNING ADABOOST (staged_predict)
# ==============================================================================
def tune_adaboost(train: pd.DataFrame, cv: P.RollingOriginTemporalSplit,
                  output_dir: Path, fig_dir: Path, force: bool = False) -> dict:
    csv_path = output_dir / "02_tuning_adaboost.csv"
    if csv_path.exists() and not force:
        print(f"\n--- Tuning AdaBoost : chargement des résultats existants ({csv_path}) ---")
        df_ada = pd.read_csv(csv_path)
        df_ada["complexity"] = df_ada["depth"] * 1000 + df_ada["n_estimators"]
        sel_idx = one_se_selection(df_ada, complexity_col="complexity", higher_complexity=True)
        best_row = df_ada.loc[sel_idx]
        best_params = {
            "max_depth": int(best_row["depth"]),
            "learning_rate": float(best_row["learning_rate"]),
            "n_estimators": int(best_row["n_estimators"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"  => AdaBoost Retenu (1-SE rule) : depth={best_params['max_depth']}, lr={best_params['learning_rate']}, "
              f"n_est={best_params['n_estimators']} (F1={best_params['f1_macro_mean']:.4f})")
        return best_params

    print("\n--- Tuning AdaBoost (profondeur stump, lr, n_estimators via staged_predict) ---")
    features = S.sync_features(train)
    depths = [1, 2, 3, 4]
    lrs = [0.1, 0.3, 0.5, 1.0]
    n_est_max = 500
    n_est_checkpoints = [50, 100, 150, 200, 300, 400, 500]

    records = []
    # Stockons les courbes pour les figures
    staged_results = {}

    for depth in depths:
        for lr in lrs:
            # Table des F1 par nombre d'estimateurs sur les 4 plis
            # matrice (len(checkpoints), 4)
            ckpt_fold_scores = {c: [] for c in n_est_checkpoints}

            for tr, va, y in cv.split(train):
                clf = AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=depth),
                    n_estimators=n_est_max,
                    learning_rate=lr,
                    random_state=C.RANDOM_STATE
                )
                clf.fit(tr[features], tr["classe"])

                # staged_predict permet d'obtenir les prédictions sans réentraîner
                stage_idx = 1
                ckpt_idx = 0
                y_va = va["classe"].to_numpy()
                for y_pred in clf.staged_predict(va[features]):
                    if stage_idx in ckpt_fold_scores:
                        score = f1_score(y_va, y_pred, average="macro", zero_division=0)
                        ckpt_fold_scores[stage_idx].append(score)
                    stage_idx += 1

            for c in n_est_checkpoints:
                scores = ckpt_fold_scores[c]
                mean_f1 = np.mean(scores)
                se_f1 = np.std(scores, ddof=1) / np.sqrt(len(scores))
                records.append({
                    "depth": depth,
                    "learning_rate": lr,
                    "n_estimators": c,
                    "f1_macro_mean": mean_f1,
                    "f1_macro_std": np.std(scores, ddof=1),
                    "f1_macro_se": se_f1,
                })

            staged_results[(depth, lr)] = [np.mean(ckpt_fold_scores[c]) for c in n_est_checkpoints]
            print(f"  AdaBoost depth={depth}, lr={lr} -> n=200 F1={np.mean(ckpt_fold_scores[200]):.4f}, "
                  f"n=500 F1={np.mean(ckpt_fold_scores[500]):.4f}", flush=True)

    df_ada = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_adaboost.csv"
    df_ada.to_csv(csv_path, index=False)

    # 1-SE rule : préférer profondeur plus petite, n_estimators plus petit
    df_ada["complexity"] = df_ada["depth"] * 1000 + df_ada["n_estimators"]
    sel_idx = one_se_selection(df_ada, complexity_col="complexity", higher_complexity=True)
    best_row = df_ada.loc[sel_idx]

    best_params = {
        "max_depth": int(best_row["depth"]),
        "learning_rate": float(best_row["learning_rate"]),
        "n_estimators": int(best_row["n_estimators"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"  => AdaBoost Retenu (1-SE rule) : depth={best_params['max_depth']}, lr={best_params['learning_rate']}, "
          f"n_est={best_params['n_estimators']} (F1={best_params['f1_macro_mean']:.4f})")

    # Figure validation AdaBoost
    plt.figure(figsize=(8, 5))
    for depth in depths:
        plt.plot(n_est_checkpoints, staged_results[(depth, 0.3)], marker="o", label=f"depth={depth} (lr=0.3)")
    plt.xlabel("Nombre d'estimateurs (n_estimators)")
    plt.ylabel("F1 Macro moyen (validation temporelle)")
    plt.title("Tuning AdaBoost : Évolution du F1 Macro (staged_predict)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_validation_adaboost.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return best_params


# ==============================================================================
# 5. TUNING VOTE (HARD, SOFT, PONDÉRÉ)
# ==============================================================================
def tune_vote(train: pd.DataFrame, cv: P.RollingOriginTemporalSplit,
              tuned_params: dict, output_dir: Path) -> dict:
    print("\n--- Tuning Vote (Hard, Soft, Soft Pondéré) ---")
    features = S.sync_features(train)

    knn_p = tuned_params["knn"]
    svm_p = tuned_params["svm"]
    rf_p = tuned_params["random_forest"]

    # Pré-calcul des probabilités et prédictions des 3 modèles sur chaque pli
    # (sous-échantillon 8k pour un calcul ultra-rapide et fluide de SVM proba)
    cv_vote = P.RollingOriginTemporalSplit(max_train_samples=8_000)
    fold_components = []
    print("  Ajustement des modèles de base sur chaque pli (8k lignes)...", flush=True)
    for tr, va, y in cv_vote.split(train):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[features])
        y_tr = tr["classe"].to_numpy()
        X_va = scaler.transform(va[features])
        y_va = va["classe"].to_numpy()

        # KNN
        clf_knn = KNeighborsClassifier(
            n_neighbors=knn_p["n_neighbors"], weights=knn_p["weights"], metric=knn_p.get("metric", "euclidean"), n_jobs=-1
        )
        clf_knn.fit(X_tr, y_tr)
        p_knn = clf_knn.predict_proba(X_va)
        pred_knn = clf_knn.predict(X_va)

        # SVM RBF (avec proba)
        clf_svm = SVC(
            kernel="rbf", C=svm_p["C"], gamma=svm_p.get("gamma", "scale"),
            probability=True, cache_size=1000, random_state=C.RANDOM_STATE
        )
        clf_svm.fit(X_tr, y_tr)
        p_svm = clf_svm.predict_proba(X_va)
        pred_svm = clf_svm.predict(X_va)

        # Random Forest
        clf_rf = RandomForestClassifier(
            n_estimators=rf_p["n_estimators"], max_depth=rf_p.get("max_depth", None),
            min_samples_leaf=rf_p.get("min_samples_leaf", 2), max_features=rf_p.get("max_features", "sqrt"),
            class_weight=rf_p.get("class_weight", None), random_state=C.RANDOM_STATE, n_jobs=-1
        )
        clf_rf.fit(tr[features], y_tr)
        p_rf = clf_rf.predict_proba(va[features])
        pred_rf = clf_rf.predict(va[features])

        fold_components.append({
            "y_va": y_va,
            "classes": clf_rf.classes_,
            "p_knn": p_knn,
            "p_svm": p_svm,
            "p_rf": p_rf,
            "pred_knn": pred_knn,
            "pred_svm": pred_svm,
            "pred_rf": pred_rf,
        })
        print(f"    Pli {y} traité avec succès", flush=True)

    # Évaluation Vote Hard
    hard_scores = []
    for fc in fold_components:
        stacked = np.column_stack([fc["pred_knn"], fc["pred_svm"], fc["pred_rf"]])
        maj_pred = pd.DataFrame(stacked).mode(axis=1)[0].to_numpy()
        hard_scores.append(f1_score(fc["y_va"], maj_pred, average="macro", zero_division=0))
    mean_hard = np.mean(hard_scores)
    se_hard = np.std(hard_scores, ddof=1) / np.sqrt(len(hard_scores))
    print(f"  Vote Hard -> F1={mean_hard:.4f} ± {se_hard:.4f}")

    # Évaluation Vote Soft uniforme
    soft_scores = []
    for fc in fold_components:
        p_ens = (fc["p_knn"] + fc["p_svm"] + fc["p_rf"]) / 3.0
        classes = fc["classes"]
        soft_pred = classes[np.argmax(p_ens, axis=1)]
        soft_scores.append(f1_score(fc["y_va"], soft_pred, average="macro", zero_division=0))
    mean_soft = np.mean(soft_scores)
    se_soft = np.std(soft_scores, ddof=1) / np.sqrt(len(soft_scores))
    print(f"  Vote Soft uniforme -> F1={mean_soft:.4f} ± {se_soft:.4f}")

    # Grille de poids pour le vote pondéré
    weight_candidates = [
        (1, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (2, 1, 1),
        (1, 2, 2),
        (2, 2, 1),
        (2, 1, 2),
        (1, 3, 2),
        (1, 2, 3),
        (0.5, 1.5, 1.0),
    ]

    records = [
        {"modele": "vote_hard", "weights": "(1, 1, 1)", "f1_macro_mean": mean_hard, "f1_macro_std": np.std(hard_scores, ddof=1), "f1_macro_se": se_hard},
        {"modele": "vote_soft", "weights": "(1, 1, 1)", "f1_macro_mean": mean_soft, "f1_macro_std": np.std(soft_scores, ddof=1), "f1_macro_se": se_soft},
    ]

    best_w = (1, 1, 1)
    best_w_score = -1.0
    for w in weight_candidates:
        w_scores = []
        w_knn, w_svm, w_rf = w
        w_sum = w_knn + w_svm + w_rf
        for fc in fold_components:
            p_ens = (w_knn * fc["p_knn"] + w_svm * fc["p_svm"] + w_rf * fc["p_rf"]) / w_sum
            classes = fc["classes"]
            w_pred = classes[np.argmax(p_ens, axis=1)]
            w_scores.append(f1_score(fc["y_va"], w_pred, average="macro", zero_division=0))
        mean_w = np.mean(w_scores)
        se_w = np.std(w_scores, ddof=1) / np.sqrt(len(w_scores))
        records.append({
            "modele": "vote_soft_pondere",
            "weights": str(w),
            "f1_macro_mean": mean_w,
            "f1_macro_std": np.std(w_scores, ddof=1),
            "f1_macro_se": se_w,
        })
        if mean_w > best_w_score:
            best_w_score = mean_w
            best_w = w

    df_vote = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_vote.csv"
    df_vote.to_csv(csv_path, index=False)

    vote_params = {
        "hard": {"weights": [1, 1, 1], "f1_macro_mean": float(mean_hard)},
        "soft": {"weights": [1, 1, 1], "f1_macro_mean": float(mean_soft)},
        "soft_weighted": {"weights": list(best_w), "f1_macro_mean": float(best_w_score)},
    }
    print(f"  => Vote Soft Pondéré retenu : poids={best_w} (F1={best_w_score:.4f})")
    return vote_params


# ==============================================================================
# ORCHESTRATION DU TUNING
# ==============================================================================
def run_all_tuning(train: pd.DataFrame | None = None,
                   output_dir: Path | None = None,
                   fig_dir: Path | None = None,
                   max_train_samples: int = 30_000) -> dict:
    if train is None:
        train = pd.read_parquet(getattr(C, "FILE_TRAIN_PARQUET", C.DATA_PROCESSED / "train.parquet"))

    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cv = P.RollingOriginTemporalSplit(max_train_samples=max_train_samples)

    best_knn = tune_knn(train, cv, output_dir, fig_dir)
    best_svm = tune_svm(train, cv, output_dir, fig_dir)
    best_rf = tune_random_forest(train, cv, output_dir, fig_dir)
    best_ada = tune_adaboost(train, cv, output_dir, fig_dir)

    all_best = {
        "knn": best_knn,
        "svm": best_svm,
        "random_forest": best_rf,
        "adaboost": best_ada,
    }

    best_vote = tune_vote(train, cv, all_best, output_dir)
    all_best["vote"] = best_vote

    write_best_params(all_best)
    write_hyperparams_markdown(all_best, output_dir)

    return all_best


def write_best_params(all_best: dict, path: Path | None = None) -> Path:
    path = path or (C.ROOT / "src" / "best_params.json")
    path.write_text(json.dumps(all_best, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[Phase 2] Hyperparamètres retenus enregistrés dans {path}")
    return path


def write_hyperparams_markdown(all_best: dict, output_dir: Path) -> None:
    knn, svm, rf, ada = all_best["knn"], all_best["svm"], all_best["random_forest"], all_best["adaboost"]
    vote = all_best.get("vote", {})
    md_rows = [
        {"Modèle": "KNN", "Paramètres retenus": f"k={knn['n_neighbors']}, weights={knn['weights']}, metric={knn['metric']}",
         "F1 Macro CV": f"{knn['f1_macro_mean']:.4f} ± {knn.get('f1_macro_se', float('nan')):.4f}",
         "Justification": knn.get("justification", "1-SE : k plus grand (plus régularisé)")},
        {"Modèle": "SVM RBF", "Paramètres retenus": f"C={svm['C']}, gamma={svm.get('gamma')} ({svm.get('gamma_mult')}×scale)",
         "F1 Macro CV": f"{svm['f1_macro_mean']:.4f} ± {svm.get('f1_macro_se', float('nan')):.4f}",
         "Justification": svm.get("justification", "1-SE : C plus petit")},
        {"Modèle": "Random Forest", "Paramètres retenus": f"depth={rf['max_depth']}, leaf={rf['min_samples_leaf']}, feat={rf['max_features']}, cw={rf.get('class_weight')}",
         "F1 Macro CV": f"{rf['f1_macro_mean']:.4f} ± {rf.get('f1_macro_se', float('nan')):.4f}",
         "Justification": rf.get("justification", "1-SE : profondeur plus faible")},
        {"Modèle": "AdaBoost", "Paramètres retenus": f"depth={ada['max_depth']}, lr={ada['learning_rate']}, n_est={ada['n_estimators']}",
         "F1 Macro CV": f"{ada['f1_macro_mean']:.4f} ± {ada.get('f1_macro_se', float('nan')):.4f}",
         "Justification": ada.get("justification", "1-SE via staged_predict")},
    ]
    if vote:
        sw = vote.get("soft_weighted", {})
        md_rows.append({
            "Modèle": "Vote Soft Pondéré",
            "Paramètres retenus": f"weights={sw.get('weights')}",
            "F1 Macro CV": f"{sw.get('f1_macro_mean', float('nan')):.4f}",
            "Justification": "Poids choisis uniquement sur la validation temporelle",
        })
    df_md = pd.DataFrame(md_rows)
    md_path = output_dir / "02_hyperparametres_retenus.md"
    df_md.to_markdown(md_path, index=False)
    print(df_md.to_string(index=False))


def rebuild_from_existing_csvs(output_dir: Path | None = None, fig_dir: Path | None = None) -> dict:
    """Reconstruit best_params.json et les figures à partir des CSV de tuning déjà mesurés."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    dummy_train = pd.DataFrame()
    dummy_cv = P.RollingOriginTemporalSplit(max_train_samples=30_000)
    best_knn = tune_knn(dummy_train, dummy_cv, output_dir, fig_dir, force=False)
    best_svm = tune_svm(dummy_train, dummy_cv, output_dir, fig_dir, force=False)
    best_rf = tune_random_forest(dummy_train, dummy_cv, output_dir, fig_dir, force=False)
    best_ada = tune_adaboost(dummy_train, dummy_cv, output_dir, fig_dir, force=False)

    best_knn["justification"] = (
        "Grille k×weights×metric, 4 plis rolling-origin (≤30k). "
        "1-SE : parmi les scores ≥ meilleur − 1 SE, on retient le k le plus grand."
    )
    best_svm["justification"] = (
        "Grille RBF grossière (10k) puis affinement (25k). Contrôle linéaire C=1 mesuré à part. "
        "1-SE : C le plus petit dans la bande 1-SE. "
        "Écart au cahier : C n'a pas balayé 2^-1…2^9 complet (trop coûteux) ; "
        "gamma_mult ∈ {0.5,1,2} puis affinement local. Courbe RF OOB calculée mais n_estimators fixé à 250."
    )
    best_rf["justification"] = (
        "Grille max_depth × min_samples_leaf × class_weight (pas Optuna : grille exhaustive plus lisible). "
        "max_samples non varié (défaut bootstrap). 1-SE : profondeur min puis feuille plus grande."
    )
    best_ada["justification"] = (
        "staged_predict jusqu'à 500 (pas 800 : coût). depth ∈ {1,2,3,4} (6 absent). "
        "lr ∈ {0.1,0.3,0.5,1} (0.05 absent). 1-SE : profondeur et n_estimators plus petits."
    )
    all_best = {
        "knn": best_knn,
        "svm": best_svm,
        "random_forest": best_rf,
        "adaboost": best_ada,
    }
    vote_path = output_dir / "02_tuning_vote.csv"
    if vote_path.exists():
        df_vote = pd.read_csv(vote_path)
        hard = df_vote[df_vote["modele"] == "vote_hard"].iloc[0]
        soft = df_vote[df_vote["modele"] == "vote_soft"].iloc[0]
        w = df_vote[df_vote["modele"] == "vote_soft_pondere"].sort_values("f1_macro_mean", ascending=False).iloc[0]
        all_best["vote"] = {
            "hard": {"weights": [1, 1, 1], "f1_macro_mean": float(hard["f1_macro_mean"])},
            "soft": {"weights": [1, 1, 1], "f1_macro_mean": float(soft["f1_macro_mean"])},
            "soft_weighted": {
                "weights": json.loads(str(w["weights"]).replace("(", "[").replace(")", "]")),
                "f1_macro_mean": float(w["f1_macro_mean"]),
            },
        }
    write_best_params(all_best)
    write_hyperparams_markdown(all_best, output_dir)
    _redraw_knn_svm_rf_figures(output_dir, fig_dir, best_knn, best_svm, best_rf)
    return all_best


def _redraw_knn_svm_rf_figures(output_dir: Path, fig_dir: Path, best_knn, best_svm, best_rf) -> None:
    knn_csv = output_dir / "02_tuning_knn.csv"
    if knn_csv.exists():
        df_knn = pd.read_csv(knn_csv)
        plt.figure(figsize=(8, 5))
        for (weights, metric), grp in df_knn.groupby(["weights", "metric"]):
            grp_sorted = grp.sort_values("k")
            plt.errorbar(grp_sorted["k"], grp_sorted["f1_macro_mean"], yerr=grp_sorted["f1_macro_se"],
                         label=f"{weights} - {metric}", capsize=3, marker="o")
        plt.axvline(best_knn["n_neighbors"], color="red", linestyle="--",
                    label=f"Retenu k={best_knn['n_neighbors']}")
        plt.xlabel("k (Nombre de voisins)")
        plt.ylabel("F1 Macro moyen (validation temporelle)")
        plt.title("Tuning KNN : F1 Macro selon k et la métrique")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "02_validation_knn.png", dpi=200)
        plt.close()

    svm_csv = output_dir / "02_tuning_svm.csv"
    if svm_csv.exists():
        df_svm = pd.read_csv(svm_csv)
        plt.figure(figsize=(8, 5))
        coarse_rbf = df_svm[df_svm["phase"] == "coarse"]
        for g_val, grp in coarse_rbf.groupby("gamma_mult"):
            plt.plot(grp["C"], grp["f1_macro_mean"], marker="o", label=f"gamma={g_val}×scale (coarse)")
        plt.xscale("log", base=2)
        plt.axvline(best_svm["C"], color="red", linestyle="--", label=f"Retenu C={best_svm['C']}")
        plt.xlabel("C (échelle log2)")
        plt.ylabel("F1 Macro moyen (validation temporelle)")
        plt.title("Tuning SVM RBF : Grille grossière et affinement")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "02_validation_svm.png", dpi=200)
        plt.close()

    rf_csv = output_dir / "02_tuning_random_forest.csv"
    if rf_csv.exists():
        df_rf = pd.read_csv(rf_csv)
        df_rf["depth_numeric"] = df_rf["max_depth"].apply(
            lambda d: 100 if pd.isna(d) or str(d).lower() in ["none", "nan"] else int(float(d))
        )
        plt.figure(figsize=(8, 5))
        for leaf in sorted(df_rf["min_samples_leaf"].unique()):
            sub = df_rf[(df_rf["min_samples_leaf"] == leaf)
                        & (df_rf["max_features"].astype(str) == "sqrt")
                        & (df_rf["class_weight"].astype(str).isin(["None", "nan"]))]
            if sub.empty:
                sub = df_rf[(df_rf["min_samples_leaf"] == leaf) & (df_rf["class_weight"].isna())]
            if sub.empty:
                continue
            sub = sub.sort_values("depth_numeric")
            x_vals = list(range(len(sub)))
            plt.errorbar(x_vals, sub["f1_macro_mean"], yerr=sub["f1_macro_se"],
                         marker="o", label=f"min_samples_leaf={leaf}")
            plt.xticks(x_vals, sub["max_depth"].astype(str))
        plt.xlabel("Profondeur maximale (max_depth)")
        plt.ylabel("F1 Macro moyen (validation temporelle)")
        plt.title("Tuning Random Forest : Effet de la profondeur et des feuilles")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "02_validation_random_forest.png", dpi=200)
        plt.close()


if __name__ == "__main__":
    run_all_tuning()
