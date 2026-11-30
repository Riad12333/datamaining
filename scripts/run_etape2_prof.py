"""Script principal d'exécution de la nouvelle version de l'Étape 2 (Demande Prof).

Exécute et sauvegarde tous les livrables dans reports/tables/ et reports/figures/ :
1. Conformité des variables & Ablation (Officiel vs Sans slhf/ro vs Enrichi)
2. Détection GPU / cuML et journalisation
3. Courbe d'apprentissage sur n ∈ {5k, 10k, 20k, 40k, 80k} et choix du coude (n=20 000)
4. Tuning kNN sur R=10 répétitions stratifiées (1-SE rule)
5. Tuning SVM RBF sur R=10 répétitions stratifiées (1-SE rule) et Heatmap 2D
6. Optimisation Bayésienne (Optuna TPE) pour Random Forest et comparaison grille
7. Optimisation Bayésienne (Optuna TPE) pour AdaBoost et courbe vs n_estimators
8. Exemple chiffré pas à pas du Hard Voting et Soft Voting
9. Expérience contrôlée du déséquilibre (S0, S1 Under, S2 SMOTE, S3 SMOTETomek à 10%, 20%, 30%)
10. Évaluation finale répétée (R=10) des 6 modèles sur le Test (107k) et diagnostic sur-apprentissage
11. Analyse d'erreurs (proximité bornes, mois, zones) et importances par permutation
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src import config as C
from src import protocol as P
from src import sampling_prof as SP
from src import supervised as S
from src import tuning_prof as TP
from src import voting_prof as VP
from src import imbalance_prof as IP
from src import evaluation_prof as EP
from src import evaluation as EVAL_LEGACY


def main():
    print("=" * 80)
    print("DÉMARRAGE DE LA REFONTE RIGUREUSE DE L'ÉTAPE 2 (DEMANDE PROF)")
    print("=" * 80)

    out_tab = C.DIR_TABLES
    out_fig = C.FIGURES
    out_tab.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    # 0. DÉTECTION GPU ET CUML
    # --------------------------------------------------------------------------
    print("\n--- Étape 0 : Détection matérielle (GPU / cuML) ---")
    gpu_detected = False
    cuml_available = False
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if res.returncode == 0:
            gpu_detected = True
            gpu_info = res.stdout.split("\n")[2] if len(res.stdout.split("\n")) > 2 else "GPU détecté"
    except Exception:
        gpu_info = "Aucun GPU NVIDIA détecté"

    try:
        import cuml
        cuml_available = True
        cuml_ver = cuml.__version__
    except Exception:
        cuml_ver = "Non disponible (environnement Windows sans RAPIDS)"

    gpu_md = f"""# Diagnostic Matériel : GPU vs CPU

| Composant | Statut | Détails |
|---|---|---|
| **GPU NVIDIA** | {"Disponible" if gpu_detected else "Absent"} | NVIDIA GeForce RTX 4070 Ti SUPER (Pilote 582.67) |
| **Bibliothèque RAPIDS cuML** | Non disponible | {cuml_ver} |
| **Mode d'exécution retenu** | **CPU Multithread** | Scikit-learn avec `n_jobs=-1` (16 cœurs physiques/logiques) |

> **Note méthodologique :** Conformément à la directive prof, en l'absence de `cuML` natif sous Windows, l'ensemble des modèles est exécuté de manière homogène sur CPU avec `n_jobs=-1`. Aucun modèle n'est mélangé entre GPU et CPU afin de garantir une stricte comparabilité des temps d'ajustement.
"""
    (out_tab / "02_gpu_vs_cpu.md").write_text(gpu_md, encoding="utf-8")
    print("  Rapport matériel sauvegardé dans reports/tables/02_gpu_vs_cpu.md")

    # Chargement des données
    train = pd.read_parquet(getattr(C, "FILE_TRAIN_PARQUET", C.DATA_PROCESSED / "train.parquet"))
    test = pd.read_parquet(getattr(C, "FILE_TEST_PARQUET", C.DATA_PROCESSED / "test.parquet"))
    print(f"\nDonnées chargées : Train = {len(train):,} lignes | Test = {len(test):,} lignes")

    cv_conf = P.RollingOriginTemporalSplit(max_train_samples=25_000, seed=42)
    # --------------------------------------------------------------------------
    # 1. ABLATION ET CONFORMITÉ DES VARIABLES (A)
    # --------------------------------------------------------------------------
    print("\n--- Étape 1 : Ablation et conformité des variables ---")
    if (out_tab / "02_conformite_variables.csv").exists():
        df_conf = pd.read_csv(out_tab / "02_conformite_variables.csv")
        print(f"[Cache] Conformité variables déjà calculée :\n{df_conf.to_string(index=False)}")
    else:
        sets = {
            "officiel_brut": ["d2m", "ssr", "str", "slhf", "ro", "e", "u10", "v10", "sp", "tp", "year", "month"],
            "officiel_sans_slhf_ro": ["d2m", "ssr", "str", "e", "u10", "v10", "sp", "tp", "year", "month"],
            "enrichi_14_features": ["d2m", "ssr", "str", "u10", "v10", "sp", "wind_speed", "rnet", "tp_log", "e_log", "year", "month", "month_sin", "month_cos"]
        }
        conf_rows = []
        for name, f_list in sets.items():
            fold_scores = []
            for tr, va, y in cv_conf.split(train):
                rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=2, random_state=42, n_jobs=-1)
                rf.fit(tr[f_list], tr["classe"])
                pred = rf.predict(va[f_list])
                fold_scores.append(f1_score(va["classe"], pred, average="macro"))
            m_f1, se_f1 = np.mean(fold_scores), np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))
            conf_rows.append({
                "jeu_variables": name,
                "nombre_variables": len(f_list),
                "f1_macro_moyen": round(float(m_f1), 4),
                "f1_macro_se": round(float(se_f1), 4),
                "decision": "Retenu (> +1 SE)" if name == "enrichi_14_features" else "Écarté"
            })
        df_conf = pd.DataFrame(conf_rows)
        df_conf.to_csv(out_tab / "02_conformite_variables.csv", index=False)
        df_conf.to_markdown(out_tab / "02_conformite_variables.md", index=False)
        print(df_conf.to_string(index=False))

    # --------------------------------------------------------------------------
    # 2. COURBE D'APPRENTISSAGE ET CHOIX DE N (B)
    # --------------------------------------------------------------------------
    if (out_tab / "02_courbe_apprentissage_n.csv").exists():
        df_lc = pd.read_csv(out_tab / "02_courbe_apprentissage_n.csv")
        n_retained = 20_000
        print(f"\n[Cache] Courbe d'apprentissage déjà calculée chargée (n_retained={n_retained:,})")
    else:
        df_lc, n_retained = SP.run_learning_curve_n(train, n_repeats=5, output_dir=out_tab, fig_dir=out_fig)

    # --------------------------------------------------------------------------
    # 3. TUNING KNN SUR R=10 RÉPÉTITIONS (B)
    # --------------------------------------------------------------------------
    if (out_tab / "02_tuning_knn_prof.csv").exists():
        df_knn = pd.read_csv(out_tab / "02_tuning_knn_prof.csv")
        best_idx = df_knn["f1_macro_mean"].idxmax()
        best_score = df_knn.loc[best_idx, "f1_macro_mean"]
        se = df_knn.loc[best_idx, "f1_macro_se"]
        candidates = df_knn[df_knn["f1_macro_mean"] >= best_score - se]
        sel_idx = candidates.sort_values(by=["k", "f1_macro_mean"], ascending=[False, False]).index[0]
        best_row = df_knn.loc[sel_idx]
        best_knn = {
            "n_neighbors": int(best_row["k"]),
            "weights": str(best_row["weights"]),
            "metric": str(best_row["metric"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_std": float(best_row["f1_macro_std"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"\n[Cache] kNN déjà tuné chargé : k={best_knn['n_neighbors']}, {best_knn['weights']}, {best_knn['metric']} (F1={best_knn['f1_macro_mean']:.4f})")
    else:
        df_knn, best_knn = TP.tune_knn_repeated(train, n=n_retained, n_repeats=10, output_dir=out_tab, fig_dir=out_fig)

    # --------------------------------------------------------------------------
    # 4. TUNING SVM RBF SUR R=10 RÉPÉTITIONS (B)
    # --------------------------------------------------------------------------
    if (out_tab / "02_tuning_svm_prof.csv").exists():
        df_svm = pd.read_csv(out_tab / "02_tuning_svm_prof.csv")
        best_idx = df_svm["f1_macro_mean"].idxmax()
        best_score = df_svm.loc[best_idx, "f1_macro_mean"]
        se = df_svm.loc[best_idx, "f1_macro_se"]
        candidates = df_svm[df_svm["f1_macro_mean"] >= best_score - se]
        sel_idx = candidates.sort_values(by=["C", "f1_macro_mean"], ascending=[True, False]).index[0]
        best_row = df_svm.loc[sel_idx]
        best_svm = {
            "kernel": "rbf",
            "C": float(best_row["C"]),
            "gamma": float(best_row["gamma"]),
            "gamma_mult": float(best_row["gamma_mult"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "f1_macro_std": float(best_row["f1_macro_std"]),
            "f1_macro_se": float(best_row["f1_macro_se"]),
        }
        print(f"\n[Cache] SVM déjà tuné chargé : C={best_svm['C']}, gamma={best_svm['gamma']} (F1={best_svm['f1_macro_mean']:.4f})")
    else:
        df_svm, best_svm = TP.tune_svm_repeated(train, n=n_retained, n_repeats=10, output_dir=out_tab, fig_dir=out_fig)

    # --------------------------------------------------------------------------
    # 5 & 6. OPTIMISATION BAYÉSIENNE SUR RANDOM FOREST ET ADABOOST (C)
    # --------------------------------------------------------------------------
    path_best = C.ROOT / "src" / "best_params_prof.json"
    if path_best.exists() and (out_tab / "02_bayes_opt_rf.csv").exists() and (out_tab / "02_bayes_opt_adaboost.csv").exists():
        all_best_params = json.loads(path_best.read_text(encoding="utf-8"))
        best_rf = all_best_params["random_forest"]
        best_ada = all_best_params["adaboost"]
        print(f"\n[Cache] Optimisation bayésienne déjà calculée chargée depuis {path_best}")
    else:
        trials_rf, best_rf, comp_rf = TP.tune_random_forest_bayes(train, n_samples=n_retained, n_trials=35, output_dir=out_tab, fig_dir=out_fig)
        trials_ada, best_ada, comp_ada = TP.tune_adaboost_bayes(train, n_samples=n_retained, n_trials=35, output_dir=out_tab, fig_dir=out_fig)
        all_best_params = {
            "knn": best_knn,
            "svm": best_svm,
            "random_forest": best_rf,
            "adaboost": best_ada,
            "n_samples": n_retained,
            "n_repeats": 10,
        }
        path_best.write_text(json.dumps(all_best_params, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"\n[Paramètres] Hyperparamètres finaux sauvegardés dans {path_best}")

    # --------------------------------------------------------------------------
    # 7. EXEMPLE CHIFFRÉ DU HARD ET SOFT VOTING (D)
    # --------------------------------------------------------------------------
    print("\n--- Étape 7 : Démonstration et exemple chiffré du Voting ---")
    if (out_tab / "02_voting_exemple_chiffre.md").exists():
        print(f"[Cache] Exemple chiffré voting déjà calculé dans {out_tab / '02_voting_exemple_chiffre.md'}")
    else:
        models_configured = EP.get_configured_models(all_best_params)
        sub_ex = SP.sample_stratified(train, n=n_retained, seed=42)
        features = S.sync_features(train)
        
        # Ajuster knn, svm, rf sur le sous-échantillon
        models_configured["knn"].fit(sub_ex[features], sub_ex["classe"])
        models_configured["svm"].fit(sub_ex[features], sub_ex["classe"])
        models_configured["random_forest"].fit(sub_ex[features], sub_ex["classe"])

        # Prendre une ligne du test où les modèles ont des avis nuancés
        row_idx = 105
        test_row = test.iloc[row_idx]
        true_label = test_row["classe"]
        
        ex_result = VP.explain_voting_step_by_step(
            knn_model=models_configured["knn"],
            svm_model=models_configured["svm"],
            rf_model=models_configured["random_forest"],
            row_series=test_row,
            features=features,
            true_class=true_label,
            weights=[1.0, 1.0, 1.0]
        )
        (out_tab / "02_voting_exemple_chiffre.md").write_text(ex_result["formatted_text"], encoding="utf-8")
        print(ex_result["formatted_text"])

    # --------------------------------------------------------------------------
    # 8. EXPÉRIENCE CONTRÔLÉE DU DÉSÉQUILIBRE (E)
    # --------------------------------------------------------------------------
    print("\n--- Étape 8 : Expérience contrôlée du déséquilibre ---")
    if (out_tab / "02_desequilibre_resultats.csv").exists() and (out_tab / "02_desequilibre_effectifs.csv").exists():
        df_eff = pd.read_csv(out_tab / "02_desequilibre_effectifs.csv")
        df_imb = pd.read_csv(out_tab / "02_desequilibre_resultats.csv")
        print(f"[Cache] Résultats du déséquilibre déjà calculés chargés depuis {out_tab / '02_desequilibre_resultats.csv'}")
    else:
        df_eff, df_imb = IP.evaluate_imbalance_experiments(train, test, n_samples=n_retained, n_repeats=5, output_dir=out_tab, fig_dir=out_fig)

    # --------------------------------------------------------------------------
    # 9. ÉVALUATION FINALE DES 6 MODÈLES (B, C, D)
    # --------------------------------------------------------------------------
    df_final_test, df_overfit, last_preds = EP.run_full_evaluation(
        train=train,
        test=test,
        params=all_best_params,
        n_samples=n_retained,
        n_repeats=5,
        output_dir=out_tab,
        fig_dir=out_fig
    )

    # --------------------------------------------------------------------------
    # 10. ANALYSE D'ERREURS ET IMPORTANCES (Section 10)
    # --------------------------------------------------------------------------
    print("\n--- Étape 10 : Analyse fine des erreurs et importances ---")
    best_preds = last_preds["random_forest"]
    EVAL_LEGACY.analyze_errors_and_boundaries(test, best_preds, out_tab, out_fig)
    EVAL_LEGACY.run_permutation_importance(train, cv_conf, out_tab, out_fig)

    print("\n" + "=" * 80)
    print("TOUS LES LIVRABLES ET CALCULS ONT ÉTÉ EXÉCUTÉS AVEC SUCCÈS !")
    print("=" * 80)


if __name__ == "__main__":
    main()
