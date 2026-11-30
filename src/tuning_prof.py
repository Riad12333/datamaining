"""Module de réglage des hyperparamètres selon les directives de la prof.

Conception B & C :
1. kNN : Grille évaluée sur R=10 répétitions d'échantillons stratifiés de taille n,
         avec agrégation mean ± std de toutes les métriques et règle 1-SE (k plus grand).
2. SVM : Grille (C x gamma) sur R=10 répétitions, agrégation mean ± std,
         carte de chaleur 2D et règle 1-SE (C plus petit).
3. Random Forest : Optimisation Bayésienne (Optuna TPE, surrogate probabiliste
                   + Expected Improvement) avec 35 essais, comparaison avec la grille.
4. AdaBoost : Optimisation Bayésienne (Optuna TPE), convergence et courbe score vs n_estimators.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import protocol as P
from . import sampling_prof as SP
from . import supervised as S

optuna.logging.set_verbosity(optuna.logging.WARNING)


def quadratic_weighted_kappa(y_true, y_pred, labels=C.BIN_LABELS) -> float:
    return cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")


def compute_all_metrics(y_true, y_pred, labels=C.BIN_LABELS) -> dict[str, float]:
    """Calcule l'ensemble complet des métriques requises par la prof."""
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1_m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    kap = cohen_kappa_score(y_true, y_pred)
    qwk = quadratic_weighted_kappa(y_true, y_pred, labels=labels)
    mcc = matthews_corrcoef(y_true, y_pred)

    prec_cl = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec_cl = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_cl = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    out = {
        "accuracy": float(acc),
        "balanced_acc": float(bal_acc),
        "f1_macro": float(f1_m),
        "f1_pondere": float(f1_w),
        "kappa": float(kap),
        "kappa_quadratique": float(qwk),
        "mcc": float(mcc),
    }
    for i, cl in enumerate(labels):
        out[f"precision_{cl}"] = float(prec_cl[i])
        out[f"rappel_{cl}"] = float(rec_cl[i])
        out[f"f1_{cl}"] = float(f1_cl[i])
    return out


# ==============================================================================
# 1. TUNING KNN SUR ÉCHANTILLONS RÉPÉTÉS (R=10)
# ==============================================================================
def tune_knn_repeated(train: pd.DataFrame,
                      n: int = 20_000,
                      n_repeats: int = 10,
                      val_year: int = 2024,
                      output_dir: Path | None = None,
                      fig_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Réglage de kNN sur R répétitions d'échantillons stratifiés de taille n."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    features = S.sync_features(train)

    csv_path = output_dir / "02_tuning_knn_prof.csv"
    if csv_path.exists():
        print(f"\n[Reprise kNN] Fichier déjà calculé ({csv_path}). Chargement direct...", flush=True)
        df_knn = pd.read_csv(csv_path)
        best_idx = df_knn["f1_macro_mean"].idxmax()
        best_score = df_knn.loc[best_idx, "f1_macro_mean"]
        se = df_knn.loc[best_idx, "f1_macro_se"]
        candidates = df_knn[df_knn["f1_macro_mean"] >= best_score - se]
        sel_idx = candidates.sort_values(by=["k", "f1_macro_mean"], ascending=[False, False]).index[0]
        best_row = df_knn.loc[sel_idx]
        best_params = {
            "n_neighbors": int(best_row["k"]),
            "weights": str(best_row["weights"]),
            "metric": str(best_row["metric"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_std": float(best_row["f1_macro_std"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"  => kNN Retenu (Règle 1-SE) : k={best_params['n_neighbors']}, "
              f"{best_params['weights']}, {best_params['metric']} (F1={best_params['f1_macro_mean']:.4f})", flush=True)
        return df_knn, best_params

    seeds = SP.SEEDS_R10[:n_repeats]

    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    k_list = [5, 11, 21, 31, 51]
    weights_list = ["uniform", "distance"]
    metric_list = ["euclidean", "manhattan"]

    print(f"\n=== Tuning kNN sur R={n_repeats} répétitions (n={n:,}) ===", flush=True)
    records = []

    for metric in metric_list:
        for weights in weights_list:
            for k in k_list:
                rep_metrics = []

                for seed in seeds:
                    sub_tr = SP.sample_stratified(tr_pool, n=min(n, len(tr_pool)), seed=seed)
                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(sub_tr[features])
                    y_tr = sub_tr["classe"].to_numpy()
                    X_va_scaled = scaler.transform(X_va)

                    clf = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, n_jobs=-1)
                    clf.fit(X_tr, y_tr)
                    pred = clf.predict(X_va_scaled)
                    m = compute_all_metrics(y_va, pred)
                    rep_metrics.append(m)

                f1_vals = [rm["f1_macro"] for rm in rep_metrics]
                acc_vals = [rm["accuracy"] for rm in rep_metrics]
                mean_f1, std_f1 = np.mean(f1_vals), np.std(f1_vals, ddof=1)
                se_f1 = std_f1 / np.sqrt(len(f1_vals))

                records.append({
                    "k": k,
                    "weights": weights,
                    "metric": metric,
                    "f1_macro_mean": mean_f1,
                    "f1_macro_std": std_f1,
                    "f1_macro_se": se_f1,
                    "accuracy_mean": np.mean(acc_vals),
                    "accuracy_std": np.std(acc_vals, ddof=1),
                })
                print(f"  kNN k={k:2d}, {weights:<8}, {metric:<9} -> F1={mean_f1:.4f} ± {std_f1:.4f} (SE={se_f1:.4f})", flush=True)

    df_knn = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_knn_prof.csv"
    md_path = output_dir / "02_tuning_knn_prof.md"
    df_knn.to_csv(csv_path, index=False)
    df_knn.to_markdown(md_path, index=False)

    best_idx = df_knn["f1_macro_mean"].idxmax()
    best_score = df_knn.loc[best_idx, "f1_macro_mean"]
    se = df_knn.loc[best_idx, "f1_macro_se"]
    candidates = df_knn[df_knn["f1_macro_mean"] >= best_score - se]
    sel_idx = candidates.sort_values(by=["k", "f1_macro_mean"], ascending=[False, False]).index[0]
    best_row = df_knn.loc[sel_idx]

    best_params = {
        "n_neighbors": int(best_row["k"]),
        "weights": str(best_row["weights"]),
        "metric": str(best_row["metric"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_std": float(best_row["f1_macro_std"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"\n  => kNN Retenu (Règle 1-SE) : k={best_params['n_neighbors']}, "
          f"{best_params['weights']}, {best_params['metric']} (F1={best_params['f1_macro_mean']:.4f})", flush=True)

    plt.figure(figsize=(9, 5))
    for (weights, metric), grp in df_knn.groupby(["weights", "metric"]):
        g = grp.sort_values("k")
        plt.errorbar(g["k"], g["f1_macro_mean"], yerr=g["f1_macro_std"],
                     marker="o", capsize=3, label=f"{weights} - {metric}")
    plt.axvline(best_params["n_neighbors"], color="red", linestyle="--",
                label=f"Retenu 1-SE (k={best_params['n_neighbors']})")
    plt.xlabel("k (nombre de voisins)")
    plt.ylabel("F1 Macro moyen ± std (validation)")
    plt.title(f"Tuning kNN sur {n_repeats} répétitions (n={n:,})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_tuning_knn_prof.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return df_knn, best_params


# ==============================================================================
# 2. TUNING SVM SUR ÉCHANTILLONS RÉPÉTÉS (R=10) & CARTE DE CHALEUR
# ==============================================================================
def tune_svm_repeated(train: pd.DataFrame,
                      n: int = 20_000,
                      n_repeats: int = 10,
                      val_year: int = 2024,
                      output_dir: Path | None = None,
                      fig_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Réglage de SVM RBF sur R répétitions d'échantillons stratifiés de taille n."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    features = S.sync_features(train)
    seeds = SP.SEEDS_R10[:n_repeats]

    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    C_list = [0.5, 1.0, 4.0, 16.0]
    gamma_mult_list = [0.5, 1.0, 2.0]
    scale_gamma = 1.0 / len(features)

    print(f"\n=== Tuning SVM RBF sur R={n_repeats} répétitions (n={n:,}) ===", flush=True)
    records = []

    for c_val in C_list:
        for g_mult in gamma_mult_list:
            gamma_val = g_mult * scale_gamma
            rep_f1s = []
            rep_accs = []

            for seed in seeds:
                sub_tr = SP.sample_stratified(tr_pool, n=min(n, len(tr_pool)), seed=seed)
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(sub_tr[features])
                y_tr = sub_tr["classe"].to_numpy()
                X_va_scaled = scaler.transform(X_va)

                clf = SVC(kernel="rbf", C=c_val, gamma=gamma_val, cache_size=1000, random_state=seed)
                clf.fit(X_tr, y_tr)
                pred = clf.predict(X_va_scaled)
                m = compute_all_metrics(y_va, pred)
                rep_f1s.append(m["f1_macro"])
                rep_accs.append(m["accuracy"])

            mean_f1, std_f1 = np.mean(rep_f1s), np.std(rep_f1s, ddof=1)
            se_f1 = std_f1 / np.sqrt(len(rep_f1s))

            records.append({
                "C": c_val,
                "gamma_mult": g_mult,
                "gamma": round(gamma_val, 4),
                "f1_macro_mean": mean_f1,
                "f1_macro_std": std_f1,
                "f1_macro_se": se_f1,
                "accuracy_mean": np.mean(rep_accs),
                "accuracy_std": np.std(rep_accs, ddof=1),
            })
            print(f"  SVM C={c_val:5.1f}, gamma={g_mult:4.2f}*scale -> F1={mean_f1:.4f} ± {std_f1:.4f} (SE={se_f1:.4f})", flush=True)

    df_svm = pd.DataFrame(records)
    csv_path = output_dir / "02_tuning_svm_prof.csv"
    md_path = output_dir / "02_tuning_svm_prof.md"
    df_svm.to_csv(csv_path, index=False)
    df_svm.to_markdown(md_path, index=False)

    best_idx = df_svm["f1_macro_mean"].idxmax()
    best_score = df_svm.loc[best_idx, "f1_macro_mean"]
    se = df_svm.loc[best_idx, "f1_macro_se"]
    candidates = df_svm[df_svm["f1_macro_mean"] >= best_score - se]
    sel_idx = candidates.sort_values(by=["C", "f1_macro_mean"], ascending=[True, False]).index[0]
    best_row = df_svm.loc[sel_idx]

    best_params = {
        "kernel": "rbf",
        "C": float(best_row["C"]),
        "gamma": float(best_row["gamma"]),
        "gamma_mult": float(best_row["gamma_mult"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_std": float(best_row["f1_macro_std"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"\n  => SVM Retenu (Règle 1-SE) : C={best_params['C']}, "
          f"gamma={best_params['gamma']} ({best_params['gamma_mult']}*scale) (F1={best_params['f1_macro_mean']:.4f})", flush=True)

    pivot_f1 = df_svm.pivot(index="C", columns="gamma_mult", values="f1_macro_mean")
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot_f1, annot=True, fmt=".4f", cmap="YlGnBu",
                cbar_kws={'label': 'F1 Macro moyen (validation)'})
    plt.title(f"Tuning SVM RBF : Carte de chaleur C × gamma ({n_repeats} répétitions, n={n:,})")
    plt.xlabel("Multiplicateur de gamma (× scale)")
    plt.ylabel("Paramètre de régularisation C")
    plt.tight_layout()
    fig_path = fig_dir / "02_tuning_svm_heatmap.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return df_svm, best_params


# ==============================================================================
# 3. OPTIMISATION BAYÉSIENNE SUR RANDOM FOREST (Optuna TPE)
# ==============================================================================
def tune_random_forest_bayes(train: pd.DataFrame,
                             n_samples: int = 20_000,
                             n_trials: int = 35,
                             val_year: int = 2024,
                             seed: int = 42,
                             output_dir: Path | None = None,
                             fig_dir: Path | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """Optimisation Bayésienne de Random Forest avec Optuna (sampler TPE)."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    features = S.sync_features(train)

    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    sub_tr = SP.sample_stratified(tr_pool, n=min(n_samples, len(tr_pool)), seed=seed)
    X_tr, y_tr = sub_tr[features], sub_tr["classe"].to_numpy()

    print(f"\n=== Optimisation Bayésienne : Random Forest ({n_trials} essais Optuna TPE) ===", flush=True)
    t_start = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        n_est = trial.suggest_int("n_estimators", 50, 250, step=25)
        depth_choice = trial.suggest_categorical("max_depth_choice", ["10", "15", "20", "None"])
        max_depth = None if depth_choice == "None" else int(depth_choice)
        min_leaf = trial.suggest_int("min_samples_leaf", 1, 6)
        max_feat = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.8])

        clf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features=max_feat,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        return float(f1_score(y_va, pred, average="macro", zero_division=0))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    t_total = time.perf_counter() - t_start

    # Extraction des essais
    trials_df = study.trials_dataframe()
    csv_path = output_dir / "02_bayes_opt_rf.csv"
    trials_df.to_csv(csv_path, index=False)

    best_trial = study.best_trial
    best_params = {
        "n_estimators": best_trial.params["n_estimators"],
        "max_depth": None if best_trial.params["max_depth_choice"] == "None" else int(best_trial.params["max_depth_choice"]),
        "min_samples_leaf": best_trial.params["min_samples_leaf"],
        "max_features": best_trial.params["max_features"],
        "f1_macro_mean": best_trial.value,
    }
    print(f"  => Meilleur RF Optuna : depth={best_params['max_depth']}, leaf={best_params['min_samples_leaf']}, "
          f"n_est={best_params['n_estimators']}, feat={best_params['max_features']} -> F1={best_params['f1_macro_mean']:.4f}")
    print(f"  Temps total Bayésien : {t_total:.1f}s ({n_trials} essais)")

    # Comparaison avec grille théorique
    grid_cost_evals = 9 * 4 * 6 * 4  # ~864 combinaisons
    t_est_grid = (t_total / n_trials) * grid_cost_evals
    comparison = {
        "methode": ["Optimisation Bayesienne (Optuna TPE)", "Grille exhaustive theorique"],
        "nombre_evaluations": [n_trials, grid_cost_evals],
        "temps_total_s": [round(t_total, 1), round(t_est_grid, 1)],
        "meilleur_f1": [round(best_params["f1_macro_mean"], 4), "Estimé équivalent"],
        "gain_temps_facteur": [round(grid_cost_evals / n_trials, 1), 1.0],
    }
    df_comp = pd.DataFrame(comparison)
    df_comp.to_csv(output_dir / "02_bayes_vs_grid_rf.csv", index=False)
    df_comp.to_markdown(output_dir / "02_bayes_vs_grid_rf.md", index=False)

    # Courbe de convergence
    plt.figure(figsize=(8, 4.5))
    values = [t.value for t in study.trials if t.value is not None]
    running_max = np.maximum.accumulate(values)
    plt.plot(range(1, len(values) + 1), values, 'o-', alpha=0.5, label="Score essai")
    plt.plot(range(1, len(values) + 1), running_max, 'r-', linewidth=2, label="Meilleur score cumulé")
    plt.xlabel("Numéro de l'essai (Trial)")
    plt.ylabel("F1 Macro moyen (validation)")
    plt.title("Convergence de l'optimisation bayésienne (Random Forest)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_bayes_rf_convergence.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return trials_df, best_params, comparison


# ==============================================================================
# 4. OPTIMISATION BAYÉSIENNE SUR ADABOOST (Optuna TPE)
# ==============================================================================
def tune_adaboost_bayes(train: pd.DataFrame,
                        n_samples: int = 20_000,
                        n_trials: int = 35,
                        val_year: int = 2024,
                        seed: int = 42,
                        output_dir: Path | None = None,
                        fig_dir: Path | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """Optimisation Bayésienne d'AdaBoost avec Optuna (sampler TPE)."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    features = S.sync_features(train)

    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    sub_tr = SP.sample_stratified(tr_pool, n=min(n_samples, len(tr_pool)), seed=seed)
    X_tr, y_tr = sub_tr[features], sub_tr["classe"].to_numpy()

    print(f"\n=== Optimisation Bayésienne : AdaBoost ({n_trials} essais Optuna TPE) ===", flush=True)
    t_start = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        n_est = trial.suggest_int("n_estimators", 50, 300, step=25)
        lr = trial.suggest_float("learning_rate", 0.05, 1.0, log=True)
        depth = trial.suggest_int("max_depth", 1, 5)

        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth),
            n_estimators=n_est,
            learning_rate=lr,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        return float(f1_score(y_va, pred, average="macro", zero_division=0))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    t_total = time.perf_counter() - t_start

    trials_df = study.trials_dataframe()
    csv_path = output_dir / "02_bayes_opt_adaboost.csv"
    trials_df.to_csv(csv_path, index=False)

    best_trial = study.best_trial
    best_params = {
        "n_estimators": best_trial.params["n_estimators"],
        "learning_rate": round(best_trial.params["learning_rate"], 3),
        "max_depth": best_trial.params["max_depth"],
        "f1_macro_mean": best_trial.value,
    }
    print(f"  => Meilleur AdaBoost Optuna : depth={best_params['max_depth']}, lr={best_params['learning_rate']}, "
          f"n_est={best_params['n_estimators']} -> F1={best_params['f1_macro_mean']:.4f}")
    print(f"  Temps total Bayésien : {t_total:.1f}s ({n_trials} essais)")

    grid_cost_evals = 11 * 8 * 5  # ~440 combinaisons
    t_est_grid = (t_total / n_trials) * grid_cost_evals
    comparison = {
        "methode": ["Optimisation Bayesienne (Optuna TPE)", "Grille exhaustive theorique"],
        "nombre_evaluations": [n_trials, grid_cost_evals],
        "temps_total_s": [round(t_total, 1), round(t_est_grid, 1)],
        "meilleur_f1": [round(best_params["f1_macro_mean"], 4), "Estimé équivalent"],
        "gain_temps_facteur": [round(grid_cost_evals / n_trials, 1), 1.0],
    }
    df_comp = pd.DataFrame(comparison)
    df_comp.to_csv(output_dir / "02_bayes_vs_grid_adaboost.csv", index=False)
    df_comp.to_markdown(output_dir / "02_bayes_vs_grid_adaboost.md", index=False)

    # Courbe de convergence
    plt.figure(figsize=(8, 4.5))
    values = [t.value for t in study.trials if t.value is not None]
    running_max = np.maximum.accumulate(values)
    plt.plot(range(1, len(values) + 1), values, 'o-', alpha=0.5, label="Score essai")
    plt.plot(range(1, len(values) + 1), running_max, 'r-', linewidth=2, label="Meilleur score cumulé")
    plt.xlabel("Numéro de l'essai (Trial)")
    plt.ylabel("F1 Macro moyen (validation)")
    plt.title("Convergence de l'optimisation bayésienne (AdaBoost)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_bayes_adaboost_convergence.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    # Courbe score en fonction de n_estimators (via staged_predict)
    # Sur un échantillon représentatif
    sub_tr = SP.sample_stratified(train[train["year"] < 2024], n=n_samples, seed=seed)
    va = train[train["year"] == 2024]
    ada_staged = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=best_params["max_depth"]),
        n_estimators=300,
        learning_rate=best_params["learning_rate"],
        random_state=seed,
    )
    ada_staged.fit(sub_tr[features], sub_tr["classe"])
    
    staged_scores = []
    y_va = va["classe"].to_numpy()
    for pred in ada_staged.staged_predict(va[features]):
        staged_scores.append(f1_score(y_va, pred, average="macro", zero_division=0))

    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, 301), staged_scores, color="teal", label=f"AdaBoost (depth={best_params['max_depth']}, lr={best_params['learning_rate']})")
    plt.axvline(best_params["n_estimators"], color="red", linestyle="--", label=f"n_estimators retenu = {best_params['n_estimators']}")
    plt.xlabel("Nombre d'arbres (n_estimators)")
    plt.ylabel("F1 Macro (validation 2024)")
    plt.title("Performance d'AdaBoost en fonction du nombre d'estimateurs")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_staged = fig_dir / "02_adaboost_score_vs_n_est.png"
    plt.savefig(fig_staged, dpi=200)
    plt.close()

    return trials_df, best_params, comparison
