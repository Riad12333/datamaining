"""Module de rééquilibrage contrôlé (TP) selon les consignes précises de la prof.

Conception E :
1. Scénarios :
   - S0 : Aucun rééchantillonnage (référence)
   - S1 : RandomUnderSampler contrôlé (suppression de p% des classes majoritaires, p ∈ {10, 20, 30}%)
   - S2 : SMOTE contrôlé (création de p% de synthétiques pour la classe minoritaire froid, p ∈ {10, 20, 30}%)
   - S3 : SMOTETomek contrôlé (SMOTE p% partiel suivi de Tomek Links pour nettoyer les frontières)
2. PAS d'équilibrage parfait (objectif évité car destructeur de signal).
3. Tableau complet des effectifs avant/après, deltas créés/supprimés, % de la classe, % du jeu, part finale.
4. Évaluation sur kNN, SVM et Random Forest (hyperparamètres fixés identiques pour tous les scénarios).
5. Mesure de TOUTES les métriques sur validation temporelle (décision) et sur test (rapport).
"""

from __future__ import annotations

from pathlib import Path
import time

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C
from . import protocol as P
from . import sampling_prof as SP
from . import supervised as S
from .tuning_prof import compute_all_metrics


def build_sampling_strategies(counts: dict[str, int], p: int) -> dict[str, dict[str, int]]:
    """Construit les dictionnaires explicites d'effectifs cibles pour chaque scénario."""
    n_froid = counts["froid"]
    n_tempere = counts["tempere"]
    n_chaud = counts["chaud"]

    # S1 : Undersampling - supprime p% de tempere et chaud, sans descendre sous n_froid
    s1_dict = {
        "froid": n_froid,
        "tempere": max(n_froid, int(np.round(n_tempere * (1.0 - p / 100.0)))),
        "chaud": max(n_froid, int(np.round(n_chaud * (1.0 - p / 100.0)))),
    }

    # S2 : SMOTE - crée p% de synthétiques pour froid
    s2_dict = {
        "froid": int(np.round(n_froid * (1.0 + p / 100.0))),
        "tempere": n_tempere,
        "chaud": n_chaud,
    }

    return {
        "S1_Under": s1_dict,
        "S2_SMOTE": s2_dict,
    }


def compute_effectifs_table(sample_df: pd.DataFrame, p_list: list[int] = [10, 20, 30]) -> pd.DataFrame:
    """Génère le tableau détaillé des effectifs avant/après pour tous les scénarios et valeurs de p."""
    initial_counts = sample_df["classe"].value_counts().to_dict()
    n_tot_init = len(sample_df)

    rows = []
    # S0 : Aucun
    for cl in C.BIN_LABELS:
        cnt = initial_counts.get(cl, 0)
        rows.append({
            "scenario": "S0_aucun",
            "p_pct": 0,
            "classe": cl,
            "n_initial": cnt,
            "n_final": cnt,
            "delta_lignes": 0,
            "delta_pct_classe": 0.0,
            "delta_pct_dataset": 0.0,
            "part_post_sampling_pct": round(cnt / n_tot_init * 100, 2),
        })

    for p in p_list:
        strats = build_sampling_strategies(initial_counts, p)

        # S1 : Undersampling
        s1_tgt = strats["S1_Under"]
        n_tot_s1 = sum(s1_tgt.values())
        for cl in C.BIN_LABELS:
            init_c = initial_counts[cl]
            fin_c = s1_tgt[cl]
            delta = fin_c - init_c
            rows.append({
                "scenario": f"S1_Under_{p}pct",
                "p_pct": p,
                "classe": cl,
                "n_initial": init_c,
                "n_final": fin_c,
                "delta_lignes": delta,
                "delta_pct_classe": round(delta / init_c * 100, 2),
                "delta_pct_dataset": round(delta / n_tot_init * 100, 2),
                "part_post_sampling_pct": round(fin_c / n_tot_s1 * 100, 2),
            })

        # S2 : SMOTE
        s2_tgt = strats["S2_SMOTE"]
        n_tot_s2 = sum(s2_tgt.values())
        for cl in C.BIN_LABELS:
            init_c = initial_counts[cl]
            fin_c = s2_tgt[cl]
            delta = fin_c - init_c
            rows.append({
                "scenario": f"S2_SMOTE_{p}pct",
                "p_pct": p,
                "classe": cl,
                "n_initial": init_c,
                "n_final": fin_c,
                "delta_lignes": delta,
                "delta_pct_classe": round(delta / init_c * 100, 2),
                "delta_pct_dataset": round(delta / n_tot_init * 100, 2),
                "part_post_sampling_pct": round(fin_c / n_tot_s2 * 100, 2),
            })

        # S3 : SMOTETomek (SMOTE p% puis TomekLinks mesuré sur l'échantillon réel)
        features = [c for c in sample_df.columns if c not in ["classe", "time", "latitude", "longitude", "t2m_target"]]
        smote = SMOTE(sampling_strategy=s2_tgt, random_state=C.RANDOM_STATE)
        tomek = TomekLinks(n_jobs=-1)
        
        X_res, y_res = smote.fit_resample(sample_df[features], sample_df["classe"])
        X_tom, y_tom = tomek.fit_resample(X_res, y_res)
        s3_counts = pd.Series(y_tom).value_counts().to_dict()
        n_tot_s3 = len(y_tom)
        tomek_deleted = len(y_res) - len(y_tom)

        for cl in C.BIN_LABELS:
            init_c = initial_counts[cl]
            fin_c = s3_counts.get(cl, 0)
            delta = fin_c - init_c
            rows.append({
                "scenario": f"S3_SMOTETomek_{p}pct",
                "p_pct": p,
                "classe": cl,
                "n_initial": init_c,
                "n_final": fin_c,
                "delta_lignes": delta,
                "delta_pct_classe": round(delta / init_c * 100, 2),
                "delta_pct_dataset": round(delta / n_tot_init * 100, 2),
                "part_post_sampling_pct": round(fin_c / n_tot_s3 * 100, 2),
                "tomek_paires_supprimees": tomek_deleted,
            })

    return pd.DataFrame(rows)


def evaluate_imbalance_experiments(train: pd.DataFrame,
                                   test: pd.DataFrame,
                                   n_samples: int = 20_000,
                                   n_repeats: int = 5,
                                   output_dir: Path | None = None,
                                   fig_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exécute l'expérience contrôlée complète : 4 scénarios × 3 modèles × p ∈ {10, 20, 30}%."""
    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = S.sync_features(train)
    seeds = SP.SEEDS_R10[:n_repeats]
    
    # Échantillon stratifié de test pour accélération libsvm tout en conservant la représentativité
    test_sub = SP.sample_stratified(test, n=min(20_000, len(test)), seed=42)
    X_te, y_te = test_sub[features], test_sub["classe"]

    # Tableau d'effectifs sur un échantillon représentatif de taille n
    sample_ref = SP.sample_stratified(train, n=n_samples, seed=C.RANDOM_STATE)
    df_effectifs = compute_effectifs_table(sample_ref, p_list=[10, 20, 30])
    df_effectifs.to_csv(output_dir / "02_desequilibre_effectifs.csv", index=False)
    df_effectifs.to_markdown(output_dir / "02_desequilibre_effectifs.md", index=False)
    print(f"\n[Livrable] Tableau des effectifs sauvegardé dans {output_dir / '02_desequilibre_effectifs.csv'}")

    # Chargement des hyperparamètres optimisés si disponibles
    params_file = C.ROOT / "src" / "best_params_prof.json"
    p_opt = {}
    if params_file.exists():
        try:
            p_opt = json.loads(params_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    knn_p = p_opt.get("knn", {"n_neighbors": 51, "weights": "uniform", "metric": "manhattan"})
    svm_p = p_opt.get("svm", {"C": 0.5, "gamma": 0.0357})
    rf_p = p_opt.get("random_forest", {"n_estimators": 150, "max_depth": 10, "min_samples_leaf": 1, "max_features": "sqrt"})

    # Modèles avec hyperparamètres optimisés (retenus en Phase 2)
    models_dict = {
        "knn": lambda: KNeighborsClassifier(
            n_neighbors=knn_p.get("n_neighbors", 51),
            weights=knn_p.get("weights", "uniform"),
            metric=knn_p.get("metric", "manhattan"),
            n_jobs=-1
        ),
        "svm": lambda: SVC(
            kernel="rbf",
            C=svm_p.get("C", 0.5),
            gamma=svm_p.get("gamma", 0.0357),
            cache_size=2000,
            random_state=42
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=rf_p.get("n_estimators", 150),
            max_depth=rf_p.get("max_depth", 10),
            min_samples_leaf=rf_p.get("min_samples_leaf", 1),
            max_features=rf_p.get("max_features", "sqrt"),
            random_state=42,
            n_jobs=-1
        ),
    }

    # Liste des scénarios à tester
    scenarios_to_run = [("S0_aucun", 0)]
    for p in [10, 20, 30]:
        scenarios_to_run.extend([
            (f"S1_Under", p),
            (f"S2_SMOTE", p),
            (f"S3_SMOTETomek", p),
        ])

    print(f"\n=== Évaluation du rééquilibrage contrôlé ({len(scenarios_to_run)} configurations x 3 modèles x {n_repeats} répétitions) ===")
    records = []

    # Validation temporelle sur 2024
    tr_pool = train[train["year"] < 2024].reset_index(drop=True)
    va = train[train["year"] == 2024].reset_index(drop=True)
    X_va, y_va = va[features], va["classe"]

    for sc_name, p_val in scenarios_to_run:
        full_sc_name = f"{sc_name}_{p_val}pct" if p_val > 0 else sc_name
        print(f"\n>> Scénario {full_sc_name} :")

        for mod_name, mod_builder in models_dict.items():
            val_metrics = []
            test_metrics = []

            for seed in seeds:
                sub_tr = SP.sample_stratified(tr_pool, n=n_samples, seed=seed)
                counts = sub_tr["classe"].value_counts().to_dict()

                # Construction du sampler selon le scénario
                if sc_name == "S0_aucun":
                    pipe = ImbPipeline([("scaler", StandardScaler()), ("clf", mod_builder())])
                elif sc_name == "S1_Under":
                    strats = build_sampling_strategies(counts, p_val)
                    pipe = ImbPipeline([
                        ("sampler", RandomUnderSampler(sampling_strategy=strats["S1_Under"], random_state=seed)),
                        ("scaler", StandardScaler()),
                        ("clf", mod_builder())
                    ])
                elif sc_name == "S2_SMOTE":
                    strats = build_sampling_strategies(counts, p_val)
                    pipe = ImbPipeline([
                        ("scaler", StandardScaler()),
                        ("sampler", SMOTE(sampling_strategy=strats["S2_SMOTE"], random_state=seed)),
                        ("clf", mod_builder())
                    ])
                elif sc_name == "S3_SMOTETomek":
                    strats = build_sampling_strategies(counts, p_val)
                    pipe = ImbPipeline([
                        ("scaler", StandardScaler()),
                        ("smote", SMOTE(sampling_strategy=strats["S2_SMOTE"], random_state=seed)),
                        ("tomek", TomekLinks(n_jobs=-1)),
                        ("clf", mod_builder())
                    ])

                t0 = time.perf_counter()
                pipe.fit(sub_tr[features], sub_tr["classe"])
                fit_t = time.perf_counter() - t0

                # Évaluation validation (décision)
                pred_va = pipe.predict(X_va)
                m_va = compute_all_metrics(y_va, pred_va)
                m_va["temps_fit_s"] = fit_t
                val_metrics.append(m_va)

                # Évaluation test (rapport)
                pred_te = pipe.predict(X_te)
                m_te = compute_all_metrics(y_te, pred_te)
                test_metrics.append(m_te)

            # Agrégation des répétitions
            def agg_m(metric_list, prefix=""):
                keys = ["accuracy", "balanced_acc", "f1_macro", "f1_pondere",
                        "rappel_froid", "precision_froid", "f1_froid", "kappa_quadratique"]
                res = {}
                for k in keys:
                    vals = [m[k] for m in metric_list]
                    res[f"{prefix}{k}_mean"] = round(float(np.mean(vals)), 4)
                    res[f"{prefix}{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
                return res

            row = {
                "scenario": full_sc_name,
                "base_scenario": sc_name,
                "p_pct": p_val,
                "modele": mod_name,
                "temps_fit_moyen_s": round(float(np.mean([m["temps_fit_s"] for m in val_metrics])), 1),
            }
            row.update(agg_m(val_metrics, prefix="val_"))
            row.update(agg_m(test_metrics, prefix="test_"))

            records.append(row)
            print(f"  {mod_name:<14} : Val F1={row['val_f1_macro_mean']:.4f}±{row['val_f1_macro_std']:.4f} | "
                  f"Rappel Froid={row['val_rappel_froid_mean']:.4f} | Test F1={row['test_f1_macro_mean']:.4f}")

    df_results = pd.DataFrame(records)
    csv_path = output_dir / "02_desequilibre_resultats.csv"
    md_path = output_dir / "02_desequilibre_resultats.md"
    df_results.to_csv(csv_path, index=False)
    df_results.to_markdown(md_path, index=False)

    # Tracé des figures d'impact
    # Figure 1 : Effet sur Rappel, Précision et F1 de 'froid' en fonction de p
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics_to_plot = [
        ("val_rappel_froid_mean", "Rappel 'froid'"),
        ("val_precision_froid_mean", "Précision 'froid'"),
        ("val_f1_froid_mean", "F1-Score 'froid'")
    ]
    for ax, (m_col, m_title) in zip(axes, metrics_to_plot):
        for mod_name in ["knn", "svm", "random_forest"]:
            sub = df_results[(df_results["modele"] == mod_name) & (df_results["base_scenario"] == "S2_SMOTE")]
            # Ajouter le point S0 (p=0)
            s0_val = df_results[(df_results["modele"] == mod_name) & (df_results["scenario"] == "S0_aucun")][m_col].iloc[0]
            p_vals = [0] + list(sub["p_pct"])
            scores = [s0_val] + list(sub[m_col])
            ax.plot(p_vals, scores, marker="o", label=f"{mod_name} (SMOTE)")
        ax.set_xlabel("Quantité synthétique p (%)")
        ax.set_ylabel(m_title)
        ax.set_title(f"Évolution : {m_title} vs p")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "02_desequilibre_effet_froid_vs_p.png", dpi=200)
    plt.close()

    # Figure 2 : Effet global sur Accuracy et F1-Macro en fonction de p
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for mod_name in ["knn", "svm", "random_forest"]:
        for sc in ["S1_Under", "S2_SMOTE"]:
            sub = df_results[(df_results["modele"] == mod_name) & (df_results["base_scenario"] == sc)]
            s0_f1 = df_results[(df_results["modele"] == mod_name) & (df_results["scenario"] == "S0_aucun")]["val_f1_macro_mean"].iloc[0]
            s0_acc = df_results[(df_results["modele"] == mod_name) & (df_results["scenario"] == "S0_aucun")]["val_accuracy_mean"].iloc[0]
            p_vals = [0] + list(sub["p_pct"])
            f1_scores = [s0_f1] + list(sub["val_f1_macro_mean"])
            acc_scores = [s0_acc] + list(sub["val_accuracy_mean"])
            ax1.plot(p_vals, f1_scores, marker="o", label=f"{mod_name}_{sc}")
            ax2.plot(p_vals, acc_scores, marker="s", label=f"{mod_name}_{sc}")

    ax1.set_xlabel("Quantité modifiée p (%)")
    ax1.set_ylabel("F1 Macro moyen (validation)")
    ax1.set_title("F1 Macro global vs Quantité modifiée")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Quantité modifiée p (%)")
    ax2.set_ylabel("Accuracy moyenne (validation)")
    ax2.set_title("Accuracy globale vs Quantité modifiée")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "02_desequilibre_f1_acc_vs_p.png", dpi=200)
    plt.close()

    print(f"[Livrables] Résultats sauvegardés dans {csv_path} et figures dans {fig_dir}")
    return df_effectifs, df_results
