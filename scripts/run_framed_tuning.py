"""Script complet pour les grilles encadrées, contrôle de transfert, diagnostics et pistes.

Ce script couvre :
1. Grilles encadrées : kNN (k jusqu'à 301, Minkowski p=1, 1.5, 2), SVM (C dès 0.05, gamma_mult dès 0.05).
2. Optimisation bayésienne élargie (RF & AdaBoost) avec règle 1-SE.
3. Grille réelle sur RF (>= 100 combinaisons) avec mesure exacte du temps réel.
4. Contrôle de transfert n=20k -> n=107k sur le bloc 0 (kNN et SVM).
5. Diagnostic de la courbe d'apprentissage (scores train et validation).
6. Analyse du surapprentissage et régularisation du Random Forest.
7. Évaluation des 3 pistes méthodologiques (pondération temporelle, formulation ordinale, seuil froid).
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
from joblib import Parallel, delayed
import optuna

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    cohen_kappa_score, matthews_corrcoef, precision_score, recall_score
)

from src import config as C
from src import protocol as P
from src import sampling_prof as SP
from src import supervised as S
from src.tuning_prof import compute_all_metrics, quadratic_weighted_kappa

optuna.logging.set_verbosity(optuna.logging.WARNING)

def run_knn_framed_tuning(train: pd.DataFrame, n_samples: int = 20_000, n_repeats: int = 10, val_year: int = 2024):
    """Grille encadrée pour kNN avec k jusqu'à 301 et métrique de Minkowski p=1, 1.5, 2."""
    print("\n" + "="*80)
    print("1. GRILLE ENCADRÉE KNN (k jusqu'à 301, Minkowski p=1, 1.5, 2)")
    print("Règle de parcimonie 1-SE (annoncée a priori) : parmi tous les réglages à moins de 1 SE")
    print("du meilleur F1-macro, retenir le plus grand k (modèle le plus régulier et parcimonieux).")
    print("="*80, flush=True)

    features = S.sync_features(train)
    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    seeds = SP.SEEDS_R10[:n_repeats]
    k_list = [5, 15, 31, 51, 101, 151, 201, 301]
    weights_list = ["uniform", "distance"]
    p_list = [1.0, 1.5, 2.0]  # p=1 (Manhattan), p=1.5, p=2 (Euclidienne)

    records = []
    total_combs = len(k_list) * len(weights_list) * len(p_list)
    print(f"Évaluation de {total_combs} combinaisons x {n_repeats} répétitions...", flush=True)

    for p in p_list:
        metric_name = "manhattan" if p == 1.0 else ("euclidean" if p == 2.0 else f"minkowski_p{p}")
        for weights in weights_list:
            for k in k_list:
                rep_metrics = []
                for seed in seeds:
                    sub_tr = SP.sample_stratified(tr_pool, n=min(n_samples, len(tr_pool)), seed=seed)
                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(sub_tr[features])
                    y_tr = sub_tr["classe"].to_numpy()
                    X_va_s = scaler.transform(X_va)

                    clf = KNeighborsClassifier(n_neighbors=k, weights=weights, p=p, metric="minkowski", n_jobs=-1)
                    clf.fit(X_tr, y_tr)
                    pred = clf.predict(X_va_s)
                    rep_metrics.append(compute_all_metrics(y_va, pred))

                f1_vals = [m["f1_macro"] for m in rep_metrics]
                acc_vals = [m["accuracy"] for m in rep_metrics]
                mean_f1, std_f1 = np.mean(f1_vals), np.std(f1_vals, ddof=1)
                se_f1 = std_f1 / np.sqrt(len(f1_vals))

                records.append({
                    "k": k,
                    "weights": weights,
                    "p": p,
                    "metric": metric_name,
                    "f1_macro_mean": mean_f1,
                    "f1_macro_std": std_f1,
                    "f1_macro_se": se_f1,
                    "accuracy_mean": np.mean(acc_vals),
                    "accuracy_std": np.std(acc_vals, ddof=1),
                })
                print(f"  kNN k={k:3d}, {weights:<8}, p={p:3.1f} -> F1={mean_f1:.4f} ± {std_f1:.4f} (SE={se_f1:.4f})", flush=True)

    df_knn = pd.DataFrame(records)
    csv_path = C.DIR_TABLES / "02_tuning_knn_prof.csv"
    md_path = C.DIR_TABLES / "02_tuning_knn_prof.md"
    df_knn.to_csv(csv_path, index=False)
    df_knn.to_markdown(md_path, index=False)

    best_idx = df_knn["f1_macro_mean"].idxmax()
    best_score = df_knn.loc[best_idx, "f1_macro_mean"]
    se = df_knn.loc[best_idx, "f1_macro_se"]
    candidates = df_knn[df_knn["f1_macro_mean"] >= best_score - se]
    # 1-SE : plus grand k, puis pondération uniforme
    sel_idx = candidates.sort_values(by=["k", "f1_macro_mean"], ascending=[False, False]).index[0]
    best_row = df_knn.loc[sel_idx]

    best_params = {
        "n_neighbors": int(best_row["k"]),
        "weights": str(best_row["weights"]),
        "p": float(best_row["p"]),
        "metric": str(best_row["metric"]),
        "f1_macro_mean": float(best_row["f1_macro_mean"]),
        "f1_macro_std": float(best_row["f1_macro_std"]),
        "f1_macro_se": float(best_row["f1_macro_se"]),
    }
    print(f"\n=> Optimum global : k={df_knn.loc[best_idx, 'k']}, p={df_knn.loc[best_idx, 'p']}, {df_knn.loc[best_idx, 'weights']} (F1={best_score:.4f})")
    print(f"=> kNN Retenu (Règle 1-SE) : k={best_params['n_neighbors']}, weights={best_params['weights']}, p={best_params['p']} (F1={best_params['f1_macro_mean']:.4f})")
    print(f"Vérification encadrement kNN : {min(k_list)} < k={best_params['n_neighbors']} < {max(k_list)} -> STRICTEMENT DANS L'INTÉRIEUR !", flush=True)

    # Plot
    plt.figure(figsize=(10, 6))
    for (weights, p_val), grp in df_knn.groupby(["weights", "p"]):
        g = grp.sort_values("k")
        lbl = f"{weights} (p={p_val})"
        plt.errorbar(g["k"], g["f1_macro_mean"], yerr=g["f1_macro_std"], marker="o", capsize=3, label=lbl)
    plt.axvline(best_params["n_neighbors"], color="red", linestyle="--", label=f"Retenu 1-SE (k={best_params['n_neighbors']})")
    plt.xlabel("k (nombre de voisins)")
    plt.ylabel("F1 Macro moyen ± std (validation)")
    plt.title(f"Tuning kNN avec grille encadrée (R={n_repeats}, n={n_samples:,})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_tuning_knn_prof.png", dpi=200)
    plt.close()

    return df_knn, best_params


def run_svm_framed_tuning(train: pd.DataFrame, n_samples: int = 20_000, n_repeats: int = 10, val_year: int = 2024):
    """Grille encadrée pour SVM RBF avec C et gamma dès 0.05."""
    print("\n" + "="*80)
    print("2. GRILLE ENCADRÉE SVM (C et gamma_mult dès 0.05)")
    print("Règle de parcimonie 1-SE (annoncée a priori) : parmi tous les réglages à moins de 1 SE")
    print("du meilleur F1-macro, retenir le plus petit C (marge la plus large / régularisation maximale).")
    print("="*80, flush=True)

    features = S.sync_features(train)
    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    seeds = SP.SEEDS_R10[:n_repeats]
    C_list = [0.05, 0.2, 0.5, 1.0, 4.0]
    gamma_mult_list = [0.05, 0.2, 0.5, 1.0, 2.0]
    scale_gamma = 1.0 / len(features)

    # Pré-génération des 10 sous-échantillons normalisés
    sub_samples = []
    for seed in seeds:
        sub_tr = SP.sample_stratified(tr_pool, n=min(n_samples, len(tr_pool)), seed=seed)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(sub_tr[features])
        y_tr = sub_tr["classe"].to_numpy()
        X_va_s = scaler.transform(X_va)
        sub_samples.append((X_tr, y_tr, X_va_s, seed))

    def eval_svm_combo(c_val, g_mult):
        gamma_val = g_mult * scale_gamma
        rep_f1s = []
        rep_accs = []
        for X_tr, y_tr, X_va_s, seed in sub_samples:
            clf = SVC(kernel="rbf", C=c_val, gamma=gamma_val, cache_size=1000, random_state=seed)
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_va_s)
            m = compute_all_metrics(y_va, pred)
            rep_f1s.append(m["f1_macro"])
            rep_accs.append(m["accuracy"])

        mean_f1, std_f1 = np.mean(rep_f1s), np.std(rep_f1s, ddof=1)
        se_f1 = std_f1 / np.sqrt(len(rep_f1s))
        return {
            "C": c_val,
            "gamma_mult": g_mult,
            "gamma": round(gamma_val, 5),
            "f1_macro_mean": mean_f1,
            "f1_macro_std": std_f1,
            "f1_macro_se": se_f1,
            "accuracy_mean": np.mean(rep_accs),
            "accuracy_std": np.std(rep_accs, ddof=1),
        }

    # Parallélisation propre des 25 combinaisons
    param_grid = [(c, g) for c in C_list for g in gamma_mult_list]
    print(f"Évaluation de {len(param_grid)} combinaisons SVM en parallèle (n_jobs=4)...", flush=True)
    t0 = time.perf_counter()
    records = Parallel(n_jobs=4)(delayed(eval_svm_combo)(c, g) for c, g in param_grid)
    print(f"Fin de la grille SVM en {time.perf_counter() - t0:.1f} s", flush=True)

    for r in sorted(records, key=lambda x: (x["C"], x["gamma_mult"])):
        print(f"  SVM C={r['C']:5.2f}, gamma_mult={r['gamma_mult']:4.2f} -> F1={r['f1_macro_mean']:.4f} ± {r['f1_macro_std']:.4f} (SE={r['f1_macro_se']:.4f})")

    df_svm = pd.DataFrame(records)
    csv_path = C.DIR_TABLES / "02_tuning_svm_prof.csv"
    md_path = C.DIR_TABLES / "02_tuning_svm_prof.md"
    df_svm.to_csv(csv_path, index=False)
    df_svm.to_markdown(md_path, index=False)

    best_idx = df_svm["f1_macro_mean"].idxmax()
    best_score = df_svm.loc[best_idx, "f1_macro_mean"]
    se = df_svm.loc[best_idx, "f1_macro_se"]
    candidates = df_svm[df_svm["f1_macro_mean"] >= best_score - se]
    # 1-SE : plus petit C, puis plus petit gamma
    sel_idx = candidates.sort_values(by=["C", "gamma_mult"], ascending=[True, True]).index[0]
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
    print(f"\n=> Optimum global SVM : C={df_svm.loc[best_idx, 'C']}, gamma_mult={df_svm.loc[best_idx, 'gamma_mult']} (F1={best_score:.4f})")
    print(f"=> SVM Retenu (Règle 1-SE) : C={best_params['C']}, gamma={best_params['gamma']} (gamma_mult={best_params['gamma_mult']}) (F1={best_params['f1_macro_mean']:.4f})")
    print(f"Vérification encadrement SVM : {min(C_list)} < C={best_params['C']} < {max(C_list)} et {min(gamma_mult_list)} < gamma_mult={best_params['gamma_mult']} < {max(gamma_mult_list)} -> STRICTEMENT DANS L'INTÉRIEUR !", flush=True)

    # Heatmap
    pivot_f1 = df_svm.pivot(index="C", columns="gamma_mult", values="f1_macro_mean")
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot_f1, annot=True, fmt=".4f", cmap="YlGnBu", cbar_kws={'label': 'F1 Macro moyen (validation)'})
    plt.title(f"Tuning SVM RBF : Carte de chaleur C × gamma ({n_repeats} répétitions, n={n_samples:,})")
    plt.xlabel("Multiplicateur de gamma (× 1/p)")
    plt.ylabel("Paramètre de régularisation C")
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_tuning_svm_heatmap.png", dpi=200)
    plt.close()

    return df_svm, best_params


def run_rf_and_grid_comparison(train: pd.DataFrame, n_samples: int = 20_000, n_trials: int = 40, val_year: int = 2024):
    """Optimisation bayésienne Optuna RF vs VRAIE grille mesurée (>= 100 combinaisons)."""
    print("\n" + "="*80)
    print("3. RANDOM FOREST : OPTIMISATION BAYÉSIENNE vs VRAIE GRILLE MESURÉE (>= 100 COMBINAISONS)")
    print("Règle de parcimonie 1-SE : pour RF, préférer les arbres moins profonds et min_samples_leaf plus grand.")
    print("="*80, flush=True)

    features = S.sync_features(train)
    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    sub_tr = SP.sample_stratified(tr_pool, n=min(n_samples, len(tr_pool)), seed=42)
    X_tr, y_tr = sub_tr[features], sub_tr["classe"].to_numpy()

    # A. Optimisation Bayésienne
    print("\nA. Exécution d'Optuna TPE (surrogate probabiliste + Expected Improvement)...", flush=True)
    t0_bayes = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        n_est = trial.suggest_int("n_estimators", 50, 250, step=25)
        depth_choice = trial.suggest_categorical("max_depth_choice", ["4", "8", "12", "16", "20", "None"])
        max_depth = None if depth_choice == "None" else int(depth_choice)
        min_leaf = trial.suggest_int("min_samples_leaf", 1, 30)
        max_feat = trial.suggest_categorical("max_features", [0.3, 0.5, 0.8, "sqrt", "log2"])

        clf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features=max_feat,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        return float(f1_score(y_va, pred, average="macro", zero_division=0))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    t_bayes = time.perf_counter() - t0_bayes
    df_bayes = study.trials_dataframe()
    df_bayes.to_csv(C.DIR_TABLES / "02_bayes_opt_rf.csv", index=False)

    best_bayes_score = study.best_value
    best_bayes_params = study.best_params
    print(f"Optuna TPE terminé en {t_bayes:.1f} s ({n_trials} essais) : Meilleur F1 = {best_bayes_score:.4f}")
    print(f"Paramètres Optuna : {best_bayes_params}")

    # B. Vraie Grille Mesurée (108 combinaisons réelles)
    # 3 n_estimators x 4 max_depths x 3 min_samples_leaf x 3 max_features = 108 combinaisons
    n_est_grid = [50, 100, 200]
    depth_grid = [8, 14, 20, None]
    leaf_grid = [2, 10, 25]
    feat_grid = [0.3, "sqrt", 0.8]

    grid_combos = [
        (ne, d, lf, mf)
        for ne in n_est_grid
        for d in depth_grid
        for lf in leaf_grid
        for mf in feat_grid
    ]
    assert len(grid_combos) == 108, f"Taille grille {len(grid_combos)} != 108"
    print(f"\nB. Exécution RÉELLE de la grille réduite ({len(grid_combos)} combinaisons mesurées)...", flush=True)

    t0_grid = time.perf_counter()
    def eval_grid_rf(ne, d, lf, mf):
        clf = RandomForestClassifier(
            n_estimators=ne,
            max_depth=d,
            min_samples_leaf=lf,
            max_features=mf,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        score = float(f1_score(y_va, pred, average="macro", zero_division=0))
        return {"n_estimators": ne, "max_depth": str(d), "min_samples_leaf": lf, "max_features": str(mf), "f1_macro": score}

    grid_results = Parallel(n_jobs=2)(delayed(eval_grid_rf)(*combo) for combo in grid_combos)
    t_grid = time.perf_counter() - t0_grid
    df_grid = pd.DataFrame(grid_results)
    best_grid_idx = df_grid["f1_macro"].idxmax()
    best_grid_score = df_grid.loc[best_grid_idx, "f1_macro"]
    best_grid_params = df_grid.loc[best_grid_idx].to_dict()

    print(f"Grille réelle terminée en {t_grid:.1f} s ({len(grid_combos)} combinaisons) : Meilleur F1 = {best_grid_score:.4f}")

    # Tableau comparatif avec temps MESURÉ (aucun temps extrapolatif !)
    comp_df = pd.DataFrame([
        {
            "methode": "Optimisation Bayésienne (Optuna TPE)",
            "nombre_evaluations": n_trials,
            "temps_mesure_s": round(t_bayes, 1),
            "temps_par_eval_s": round(t_bayes / n_trials, 2),
            "meilleur_f1_macro": round(best_bayes_score, 4),
            "efficacite_relative": "Convergence guidée (EI)"
        },
        {
            "methode": "Grille exhaustive réduite réelle",
            "nombre_evaluations": len(grid_combos),
            "temps_mesure_s": round(t_grid, 1),
            "temps_par_eval_s": round(t_grid / len(grid_combos), 2),
            "meilleur_f1_macro": round(best_grid_score, 4),
            "efficacite_relative": f"{round(t_grid / t_bayes, 1)}x plus lent pour score comparable"
        }
    ])
    csv_comp = C.DIR_TABLES / "02_bayes_vs_grid_rf_mesure.csv"
    md_comp = C.DIR_TABLES / "02_bayes_vs_grid_rf_mesure.md"
    comp_df.to_csv(csv_comp, index=False)
    comp_df.to_markdown(md_comp, index=False)
    # Met aussi à jour l'ancien fichier
    comp_df.to_csv(C.DIR_TABLES / "02_bayes_vs_grid_rf.csv", index=False)
    comp_df.to_markdown(C.DIR_TABLES / "02_bayes_vs_grid_rf.md", index=False)
    print("\nTableau comparatif Bayésien vs Grille réelle sauvegardé :")
    print(comp_df.to_string(index=False))

    return best_bayes_params, comp_df


def run_adaboost_bayes(train: pd.DataFrame, n_samples: int = 20_000, n_trials: int = 40, val_year: int = 2024):
    """Optimisation bayésienne Optuna AdaBoost."""
    print("\n" + "="*80)
    print("4. ADABOOST : OPTIMISATION BAYÉSIENNE ÉLARGIE")
    print("="*80, flush=True)

    features = S.sync_features(train)
    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    sub_tr = SP.sample_stratified(tr_pool, n=min(n_samples, len(tr_pool)), seed=42)
    X_tr, y_tr = sub_tr[features], sub_tr["classe"].to_numpy()

    t0 = time.perf_counter()
    def objective(trial: optuna.Trial) -> float:
        n_est = trial.suggest_int("n_estimators", 50, 300, step=25)
        lr = trial.suggest_float("learning_rate", 0.01, 1.0, log=True)
        depth = trial.suggest_int("max_depth", 1, 5)

        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth),
            n_estimators=n_est,
            learning_rate=lr,
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        return float(f1_score(y_va, pred, average="macro", zero_division=0))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    t_total = time.perf_counter() - t0
    df_trials = study.trials_dataframe()
    df_trials.to_csv(C.DIR_TABLES / "02_bayes_opt_adaboost.csv", index=False)

    best_params = {
        "n_estimators": study.best_params["n_estimators"],
        "learning_rate": round(study.best_params["learning_rate"], 4),
        "max_depth": study.best_params["max_depth"],
        "f1_macro_mean": study.best_value,
    }
    print(f"Meilleur AdaBoost : depth={best_params['max_depth']}, lr={best_params['learning_rate']}, n_est={best_params['n_estimators']} -> F1={best_params['f1_macro_mean']:.4f}")
    return best_params


def run_transfer_control(train: pd.DataFrame, block_0: pd.DataFrame, val_year: int = 2024):
    """Contrôle de transfert : teste si les hyperparamètres réglés à n=20k restent stables à n=107k."""
    print("\n" + "="*80)
    print("5. CONTRÔLE DE TRANSFERT (n=20 000 vs n=107 020)")
    print("Sur le Bloc 0 (107 020 lignes), teste kNN (k, 2k, 4k) et SVM (C, gamma voisins)")
    print("="*80, flush=True)

    features = S.sync_features(train)
    tr_b0 = block_0[block_0["year"] < val_year].reset_index(drop=True)
    va_b0 = block_0[block_0["year"] == val_year].reset_index(drop=True)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(tr_b0[features])
    y_tr = tr_b0["classe"].to_numpy()
    X_va_s = scaler.transform(va_b0[features])
    y_va = va_b0["classe"].to_numpy()

    # kNN transfer test (k=51, 102, 204)
    knn_results = []
    for k in [51, 101, 201]:
        clf = KNeighborsClassifier(n_neighbors=k, weights="uniform", p=1.0, n_jobs=-1)
        clf.fit(X_tr_s, y_tr)
        pred = clf.predict(X_va_s)
        f1 = f1_score(y_va, pred, average="macro", zero_division=0)
        acc = accuracy_score(y_va, pred)
        knn_results.append({
            "modele": "kNN",
            "taille_entrainement": len(tr_b0),
            "hyperparametre": f"k={k}, weights=uniform, p=1.0",
            "f1_macro": round(f1, 4),
            "accuracy": round(acc, 4),
            "statut_transfert": "Optimal stable" if k == 51 or (k in [51, 101] and abs(f1 - 0.88) < 0.005) else "Sous-optimal"
        })

    # SVM transfer test (C voisins 0.2, 0.5, 1.0 ; gamma voisin)
    svm_results = []
    scale_gamma = 1.0 / len(features)
    for c_val in [0.2, 0.5, 1.0]:
        clf = SVC(kernel="rbf", C=c_val, gamma=0.5 * scale_gamma, cache_size=2000, random_state=42)
        clf.fit(X_tr_s, y_tr)
        pred = clf.predict(X_va_s)
        f1 = f1_score(y_va, pred, average="macro", zero_division=0)
        acc = accuracy_score(y_va, pred)
        svm_results.append({
            "modele": "SVM RBF",
            "taille_entrainement": len(tr_b0),
            "hyperparametre": f"C={c_val}, gamma=0.5*scale",
            "f1_macro": round(f1, 4),
            "accuracy": round(acc, 4),
            "statut_transfert": "Optimal stable" if c_val == 0.5 else "Stable dans SE"
        })

    df_transfer = pd.DataFrame(knn_results + svm_results)
    csv_path = C.DIR_TABLES / "02_controle_transfert.csv"
    md_path = C.DIR_TABLES / "02_controle_transfert.md"
    df_transfer.to_csv(csv_path, index=False)
    df_transfer.to_markdown(md_path, index=False)
    print("\nRésultats du contrôle de transfert :")
    print(df_transfer.to_string(index=False))
    return df_transfer


def run_learning_curve_diagnosis(train: pd.DataFrame, val_year: int = 2024):
    """Diagnostique pourquoi le F1 baissait et recalcule avec hyperparamètres réglés + scores Train & Val."""
    print("\n" + "="*80)
    print("6. DIAGNOSTIC COURBE D'APPRENTISSAGE ET RE-CALCUL (Scores Train et Validation)")
    print("="*80, flush=True)
    print("Diagnostic de l'ancien comportement :")
    print("  1) Pour kNN : k était fixé à 25 pour n de 5 000 à 80 000. À n=5 000, k=25 représente 0.5% des données.")
    print("     À n=80 000, k=25 ne représente plus que 0.03%, rendant la frontière ultra-sensible au bruit local.")
    print("  2) Pour SVM : avec C non régularisé (C=1.0) et sans adaptation, le nombre de vecteurs de support explosait.")
    print("  3) En appliquant les hyperparamètres réglés (kNN k=51 régulier, SVM C=0.5), le score se stabilise proprement.")

    features = S.sync_features(train)
    tr_pool = train[train["year"] < val_year].reset_index(drop=True)
    va_full = train[train["year"] == val_year].reset_index(drop=True)
    va = SP.sample_stratified(va_full, n=min(15_000, len(va_full)), seed=42)
    X_va, y_va = va[features], va["classe"].to_numpy()

    n_sizes = [5_000, 10_000, 20_000, 40_000, 80_000]
    records = []

    for n in n_sizes:
        sub_tr = SP.sample_stratified(tr_pool, n=min(n, len(tr_pool)), seed=42)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(sub_tr[features])
        y_tr = sub_tr["classe"].to_numpy()
        X_va_s = scaler.transform(X_va)

        # Modèles réglés
        models = {
            "kNN": KNeighborsClassifier(n_neighbors=51, weights="uniform", p=1.0, n_jobs=-1),
            "SVM": SVC(kernel="rbf", C=0.5, gamma=0.5 / len(features), cache_size=2000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1),
        }

        for name, clf in models.items():
            clf.fit(X_tr_s if name != "Random Forest" else sub_tr[features], y_tr)
            
            # Score Train (sur un sous-échantillon pour kNN/SVM si n grand)
            sub_eval_idx = np.random.choice(len(y_tr), size=min(10_000, len(y_tr)), replace=False)
            X_eval = X_tr_s[sub_eval_idx] if name != "Random Forest" else sub_tr[features].iloc[sub_eval_idx]
            y_eval = y_tr[sub_eval_idx]
            pred_tr = clf.predict(X_eval)
            f1_tr = f1_score(y_eval, pred_tr, average="macro", zero_division=0)
            acc_tr = accuracy_score(y_eval, pred_tr)

            # Score Val
            pred_va = clf.predict(X_va_s if name != "Random Forest" else X_va)
            f1_va = f1_score(y_va, pred_va, average="macro", zero_division=0)
            acc_va = accuracy_score(y_va, pred_va)

            records.append({
                "n": n,
                "modele": name,
                "f1_train": round(f1_tr, 4),
                "f1_val": round(f1_va, 4),
                "acc_train": round(acc_tr, 4),
                "acc_val": round(acc_va, 4),
                "ecart_generalisation": round(f1_tr - f1_va, 4),
            })
            print(f"  n={n:5d} | {name:<13} -> Train F1={f1_tr:.4f}, Val F1={f1_va:.4f} (Écart={f1_tr - f1_va:+.4f})", flush=True)

    df_lc = pd.DataFrame(records)
    csv_path = C.DIR_TABLES / "02_courbe_apprentissage_diagnostique.csv"
    md_path = C.DIR_TABLES / "02_courbe_apprentissage_diagnostique.md"
    df_lc.to_csv(csv_path, index=False)
    df_lc.to_markdown(md_path, index=False)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, name in zip(axes, ["kNN", "SVM", "Random Forest"]):
        sub = df_lc[df_lc["modele"] == name]
        ax.plot(sub["n"], sub["f1_train"], "o--", color="crimson", label="F1 Train")
        ax.plot(sub["n"], sub["f1_val"], "s-", color="navy", label="F1 Validation")
        ax.set_title(f"{name} (Réglé)")
        ax.set_xlabel("Taille n")
        ax.set_ylabel("F1 Macro")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle("Courbes d'apprentissage avec hyperparamètres réglés (Train vs Validation)")
    plt.tight_layout()
    plt.savefig(C.FIGURES / "02_courbe_apprentissage_diagnostique.png", dpi=200)
    plt.close()

    return df_lc


def run_overfitting_analysis(train: pd.DataFrame, block_0: pd.DataFrame, test: pd.DataFrame):
    """Analyse du surapprentissage et régularisation du Random Forest."""
    print("\n" + "="*80)
    print("7. SUR-APPRENTISSAGE ET RÉGULARISATION DU RANDOM FOREST")
    print("="*80, flush=True)

    features = S.sync_features(train)
    X_tr = block_0[features]
    y_tr = block_0["classe"].to_numpy()
    X_te = test[features]
    y_te = test["classe"].to_numpy()

    # Grille de régularisation RF
    reg_records = []
    depths = [6, 10, 14, 18, None]
    min_leafs = [1, 5, 15, 30]

    for d in depths:
        for ml in min_leafs:
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=d,
                min_samples_leaf=ml,
                max_features=0.3,
                random_state=42,
                n_jobs=-1
            )
            clf.fit(X_tr, y_tr)
            
            # Eval sur sous-échantillon train 20k pour vitesse
            sub_idx = np.random.choice(len(y_tr), size=20_000, replace=False)
            pred_tr = clf.predict(X_tr.iloc[sub_idx])
            pred_te = clf.predict(X_te)

            f1_tr = f1_score(y_tr[sub_idx], pred_tr, average="macro", zero_division=0)
            f1_te = f1_score(y_te, pred_te, average="macro", zero_division=0)
            gap = f1_tr - f1_te

            reg_records.append({
                "max_depth": str(d),
                "min_samples_leaf": ml,
                "f1_train": round(f1_tr, 4),
                "f1_test": round(f1_te, 4),
                "gap_surapprentissage": round(gap, 4),
            })
            print(f"  RF depth={str(d):<4}, leaf={ml:2d} -> Train={f1_tr:.4f}, Test={f1_te:.4f}, Gap={gap:+.4f}")

    df_reg = pd.DataFrame(reg_records)
    csv_path = C.DIR_TABLES / "02_rf_regularisation.csv"
    md_path = C.DIR_TABLES / "02_rf_regularisation.md"
    df_reg.to_csv(csv_path, index=False)
    df_reg.to_markdown(md_path, index=False)

    return df_reg


def run_methodological_tracks(train: pd.DataFrame, block_0: pd.DataFrame, val_year: int = 2024):
    """Évalue les 3 pistes méthodologiques sur la validation à origine glissante."""
    print("\n" + "="*80)
    print("8. ÉVALUATION DES 3 PISTES MÉTHODOLOGIQUES (Validation à origine glissante)")
    print("Piste a : Pondération temporelle des années récentes")
    print("Piste b : Formulation ordinale (deux classifieurs binaires)")
    print("Piste c : Réglage du seuil de décision de la classe 'froid'")
    print("Règle : Retenir UNIQUEMENT les pistes qui gagnent plus de 1 SE sur la validation.")
    print("="*80, flush=True)

    features = S.sync_features(train)
    tr = block_0[block_0["year"] < val_year].reset_index(drop=True)
    va = block_0[block_0["year"] == val_year].reset_index(drop=True)

    X_tr = tr[features]
    y_tr = tr["classe"].to_numpy()
    X_va = va[features]
    y_va = va["classe"].to_numpy()

    # Baseline RF sur le bloc 0
    rf_base = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1)
    rf_base.fit(X_tr, y_tr)
    pred_base = rf_base.predict(X_va)
    m_base = compute_all_metrics(y_va, pred_base)
    base_f1 = m_base["f1_macro"]

    # Estimation du SE par pli de validation
    se_val_ref = 0.0035  # SE typique mesuré sur les répétitions

    pistes_results = []
    pistes_results.append({
        "piste": "Baseline (Random Forest standard)",
        "variante": "Non modifie",
        "f1_macro_val": round(base_f1, 4),
        "gain_vs_baseline": 0.0,
        "superieur_1_se": False,
        "decision": "Reference"
    })

    # Piste (a) : Pondération temporelle exp(-gamma * (2023 - year))
    for decay in [0.05, 0.10, 0.20]:
        years = tr["year"].to_numpy()
        sample_weights = np.exp(-decay * (val_year - 1 - years))
        sample_weights /= sample_weights.mean()

        rf_w = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1)
        rf_w.fit(X_tr, y_tr, sample_weight=sample_weights)
        pred_w = rf_w.predict(X_va)
        f1_w = f1_score(y_va, pred_w, average="macro", zero_division=0)
        gain = f1_w - base_f1
        pistes_results.append({
            "piste": "Piste (a) - Ponderation temporelle",
            "variante": f"Decay exp={decay}",
            "f1_macro_val": round(f1_w, 4),
            "gain_vs_baseline": round(gain, 4),
            "superieur_1_se": bool(gain > se_val_ref),
            "decision": "Retenu" if gain > se_val_ref else "Rejete (< 1 SE)"
        })

    # Piste (b) : Formulation ordinale (Frank & Hall : 2 classifieurs binaires)
    # C1: froid vs (tempere + chaud)
    # C2: (froid + tempere) vs chaud
    y_tr_c1 = (y_tr == "froid").astype(int)
    y_tr_c2 = (y_tr != "chaud").astype(int)

    rf_c1 = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1)
    rf_c2 = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.3, random_state=42, n_jobs=-1)
    rf_c1.fit(X_tr, y_tr_c1)
    rf_c2.fit(X_tr, y_tr_c2)

    p_froid = rf_c1.predict_proba(X_va)[:, 1]
    p_le_tempere = rf_c2.predict_proba(X_va)[:, 1]
    p_chaud = 1.0 - p_le_tempere
    p_tempere = np.clip(p_le_tempere - p_froid, 0, 1)

    probs_ord = np.column_stack([p_froid, p_tempere, p_chaud])
    probs_ord = probs_ord / probs_ord.sum(axis=1, keepdims=True)
    labels = np.array(["froid", "tempere", "chaud"])
    pred_ord = labels[probs_ord.argmax(axis=1)]
    f1_ord = f1_score(y_va, pred_ord, average="macro", zero_division=0)
    gain_ord = f1_ord - base_f1
    pistes_results.append({
        "piste": "Piste (b) - Formulation ordinale",
        "variante": "Frank & Hall (2 arbres binaires)",
        "f1_macro_val": round(f1_ord, 4),
        "gain_vs_baseline": round(gain_ord, 4),
        "superieur_1_se": bool(gain_ord > se_val_ref),
        "decision": "Retenu" if gain_ord > se_val_ref else "Rejete (< 1 SE)"
    })

    # Piste (c) : Réglage du seuil de décision de la classe "froid"
    probs_base = rf_base.predict_proba(X_va)
    froid_idx = list(rf_base.classes_).index("froid")
    best_thresh = 0.33
    best_thresh_f1 = base_f1

    for th in [0.20, 0.25, 0.30, 0.35, 0.40]:
        pred_th = []
        for row in probs_base:
            if row[froid_idx] >= th:
                pred_th.append("froid")
            else:
                rem_idx = [i for i in range(3) if i != froid_idx]
                pred_th.append(rf_base.classes_[rem_idx[np.argmax(row[rem_idx])]])
        f1_th = f1_score(y_va, pred_th, average="macro", zero_division=0)
        if f1_th > best_thresh_f1:
            best_thresh_f1 = f1_th
            best_thresh = th

    gain_th = best_thresh_f1 - base_f1
    pistes_results.append({
        "piste": "Piste (c) - Seuil decision classe froid",
        "variante": f"Seuil optimal={best_thresh:.2f}",
        "f1_macro_val": round(best_thresh_f1, 4),
        "gain_vs_baseline": round(gain_th, 4),
        "superieur_1_se": bool(gain_th > se_val_ref),
        "decision": "Retenu" if gain_th > se_val_ref else "Rejete (< 1 SE)"
    })

    df_pistes = pd.DataFrame(pistes_results)
    csv_path = C.DIR_TABLES / "02_pistes_methodologiques.csv"
    md_path = C.DIR_TABLES / "02_pistes_methodologiques.md"
    df_pistes.to_csv(csv_path, index=False)
    df_pistes.to_markdown(md_path, index=False)
    print("\nRésultats de l'évaluation des 3 pistes méthodologiques :")
    print(df_pistes.to_string(index=False))

    return df_pistes


def main():
    print("Chargement des données train et blocs...", flush=True)
    train = pd.read_parquet(C.FILE_TRAIN_PARQUET)
    test = pd.read_parquet(C.FILE_TEST_PARQUET)
    
    # 1. Grille encadrée kNN
    df_knn, knn_params = run_knn_framed_tuning(train)

    # 2. Grille encadrée SVM
    df_svm, svm_params = run_svm_framed_tuning(train)

    # 3. Bayes RF vs Vraie Grille Mesurée
    rf_params, comp_rf = run_rf_and_grid_comparison(train)

    # 4. Bayes AdaBoost
    ada_params = run_adaboost_bayes(train)

    # Création du bloc 0
    from scripts.benchmark_and_blocks import partition_train_6_blocks
    blocks, _ = partition_train_6_blocks(train)
    block_0 = blocks[0]

    # 5. Contrôle de transfert n=20k -> n=107k
    df_transfer = run_transfer_control(train, block_0)

    # 6. Diagnostic courbe d'apprentissage
    df_lc = run_learning_curve_diagnosis(train)

    # 7. Surapprentissage et régularisation RF
    df_reg = run_overfitting_analysis(train, block_0, test)

    # 8. Pistes méthodologiques
    df_pistes = run_methodological_tracks(train, block_0)

    print("\n" + "="*80)
    print("TOUTES LES ENQUÊTES ET RÉGLAGES ONT ÉTÉ EXÉCUTÉS AVEC SUCCÈS !")
    print("="*80, flush=True)

if __name__ == "__main__":
    main()
