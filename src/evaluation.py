
"""Phases 4 et 5 : Entraînement final sur 6 blocs disjoints, modèle agrégé, et évaluation rigoureuse.

Livrables et analyses :
1. Entraînement des 7 modèles sur chacun des 6 blocs de 107 020 lignes :
   - Moyenne ± écart-type sur les 6 blocs (mesure de la sensibilité à l'échantillon d'entraînement).
2. Modèle agrégé (Ensemble des 6 blocs) :
   - Vote souple / moyen des 6 modèles disjoints -> exploite l'intégralité des 642 120 lignes.
3. Incertitude du test par Bootstrap par blocs de mois (20 blocs mensuels) :
   - Intervalles de confiance empiriques à 95 %.
   - Différences appariées de F1-macro avec IC95%.
4. Courbes d'apprentissage (Learning Curves) de 25k à 642k lignes.
5. Analyse fine des erreurs :
   - Matrices de confusion et rapports détaillés de tous les modèles.
   - Par mois calendaire, par zone géographique (Tell, Hauts Plateaux, Sahara).
   - Par distance à la frontière de décision (< 1.0 °C d'une borne).
6. Importance des variables par permutation groupée (corrélations radiatives ssr/str/rnet).
7. Expérience d'ablation systématique (sans year, sans dérivées, sans logs).
8. Calibration probabiliste et score de Brier.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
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
from . import supervised as S


def quadratic_weighted_kappa(y_true, y_pred) -> float:
    return cohen_kappa_score(y_true, y_pred, labels=C.BIN_LABELS, weights="quadratic")


# ==============================================================================
# CONSTRUCTEUR DES MODÈLES TUNÉS
# ==============================================================================
def get_tuned_models(best_params_path: Path | None = None, proba_svm: bool = True) -> dict:
    best_params_path = best_params_path or (C.ROOT / "src" / "best_params.json")
    if best_params_path.exists():
        params = json.loads(best_params_path.read_text(encoding="utf-8"))
    else:
        # Valeurs par défaut robustes si tuning pas encore exécuté
        params = {
            "knn": {"n_neighbors": 25, "weights": "distance", "metric": "euclidean"},
            "svm": {"C": 4.0, "gamma": 0.0714},
            "random_forest": {"n_estimators": 250, "max_depth": 15, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
            "adaboost": {"max_depth": 3, "learning_rate": 0.3, "n_estimators": 200},
            "vote": {"soft_weighted": {"weights": [1, 2, 2]}},
        }

    knn_p = params["knn"]
    svm_p = params["svm"]
    rf_p = params["random_forest"]
    ada_p = params["adaboost"]
    vote_weights = params.get("vote", {}).get("soft_weighted", {}).get("weights", [1, 2, 2])

    def make_knn():
        return make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=knn_p["n_neighbors"], weights=knn_p["weights"], metric=knn_p.get("metric", "euclidean"), n_jobs=-1))

    def make_svm(p=proba_svm):
        return make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=svm_p["C"], gamma=svm_p.get("gamma", "scale"),
            probability=p, cache_size=1000, random_state=C.RANDOM_STATE))

    def make_rf():
        return RandomForestClassifier(
            n_estimators=rf_p["n_estimators"], max_depth=rf_p.get("max_depth", None),
            min_samples_leaf=rf_p.get("min_samples_leaf", 2), max_features=rf_p.get("max_features", "sqrt"),
            class_weight=rf_p.get("class_weight", None), random_state=C.RANDOM_STATE, n_jobs=-1)

    def make_ada():
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=ada_p.get("max_depth", 3)),
            n_estimators=ada_p.get("n_estimators", 200), learning_rate=ada_p.get("learning_rate", 0.3),
            random_state=C.RANDOM_STATE)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "knn": make_knn(),
        "svm": make_svm(p=False),
        "random_forest": make_rf(),
        "adaboost": make_ada(),
        "vote_hard": VotingClassifier([("knn", make_knn()), ("svm", make_svm(p=False)), ("rf", make_rf())], voting="hard"),
        "vote_soft": VotingClassifier([("knn", make_knn()), ("svm", make_svm(p=True)), ("rf", make_rf())], voting="soft"),
        "vote_soft_pondere": VotingClassifier([("knn", make_knn()), ("svm", make_svm(p=True)), ("rf", make_rf())], voting="soft", weights=vote_weights),
    }
    return models


# ==============================================================================
# PHASE 4 : ENTRAÎNEMENT SUR 6 BLOCS ET MODÈLE AGRÉGÉ
# ==============================================================================
def evaluate_blocks(train: pd.DataFrame, test: pd.DataFrame,
                    blocks: list[pd.DataFrame], output_dir: Path) -> tuple[pd.DataFrame, dict]:
    print("\n--- Entraînement et évaluation sur les 6 blocs disjoints ---")
    features = S.sync_features(train)
    X_test = test[features]
    y_test = test["classe"]

    models_dict = get_tuned_models(proba_svm=False)
    # vote_soft nécessite probability=True (Platt) : trop lent à 100k × 6
    models_proba = get_tuned_models(proba_svm=True)
    for extra in ["vote_soft", "vote_soft_pondere"]:
        if extra in models_proba:
            models_dict[extra] = models_proba[extra]
    block_records = []
    # Stocker les prédictions de chaque modèle pour chaque bloc (pour le modèle agrégé)
    # mod_name -> list of probas/preds per block
    block_predictions = {m: [] for m in models_dict if m != "baseline"}
    block_predictions["_classes"] = {}
    # Mesure locale : SVM+proba ≈ 45 s à 60k, ~165 s extrapolés à 107k.
    SVM_PROBA_CAP = 60_000
    tuned_info = json.loads((C.ROOT / "src" / "best_params.json").read_text(encoding="utf-8")) if (C.ROOT / "src" / "best_params.json").exists() else {}
    vote_weights = tuned_info.get("vote", {}).get("soft_weighted", {}).get("weights", [1, 2, 3])

    # Modèles de base à entraîner par bloc
    base_models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "knn": models_dict["knn"],
        "svm": make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=tuned_info.get("svm", {}).get("C", 0.5),
            gamma=tuned_info.get("svm", {}).get("gamma", 0.025),
            probability=True, cache_size=1000, random_state=C.RANDOM_STATE)),
        "random_forest": models_dict["random_forest"],
        "adaboost": models_dict["adaboost"],
    }

    all_model_names = ["baseline", "knn", "svm", "random_forest", "adaboost", "vote_hard", "vote_soft", "vote_soft_pondere"]

    for b_idx, block in enumerate(blocks, 1):
        print(f"\n>> Bloc {b_idx}/6 ({len(block):,} lignes) :", flush=True)
        X_tr = block[features]
        y_tr = block["classe"]

        fitted = {}
        preds_test = {}
        probas_test = {}

        # 1. Entraînement des modèles de base
        for mod_name, model in base_models.items():
            t0 = time.perf_counter()
            if mod_name == "svm" and len(block) > SVM_PROBA_CAP:
                sub = block.sample(n=SVM_PROBA_CAP, random_state=C.RANDOM_STATE)
                print(f"    svm: ajustement sur sous-échantillon {SVM_PROBA_CAP:,} lignes (probability=True)", flush=True)
                model.fit(sub[features], sub["classe"])
            else:
                model.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0

            fitted[mod_name] = model
            preds_test[mod_name] = model.predict(X_test)
            if hasattr(model, "predict_proba"):
                probas_test[mod_name] = model.predict_proba(X_test)

            if mod_name != "baseline":
                block_predictions[mod_name].append(probas_test[mod_name] if mod_name in probas_test else preds_test[mod_name])
                block_predictions["_classes"][mod_name] = list(getattr(model, "classes_", C.BIN_LABELS))

            acc = accuracy_score(y_test, preds_test[mod_name])
            bal_acc = balanced_accuracy_score(y_test, preds_test[mod_name])
            f1_m = f1_score(y_test, preds_test[mod_name], average="macro", zero_division=0)
            f1_w = f1_score(y_test, preds_test[mod_name], average="weighted", zero_division=0)
            kap = cohen_kappa_score(y_test, preds_test[mod_name])
            qwk = quadratic_weighted_kappa(y_test, preds_test[mod_name])

            acc = accuracy_score(y_test, preds_test[mod_name])
            bal_acc = balanced_accuracy_score(y_test, preds_test[mod_name])
            f1_m = f1_score(y_test, preds_test[mod_name], average="macro", zero_division=0)
            f1_w = f1_score(y_test, preds_test[mod_name], average="weighted", zero_division=0)
            kap = cohen_kappa_score(y_test, preds_test[mod_name])
            qwk = quadratic_weighted_kappa(y_test, preds_test[mod_name])

            block_records.append({
                "bloc": b_idx, "modele": mod_name, "accuracy": acc, "balanced_acc": bal_acc,
                "f1_macro": f1_m, "f1_pondere": f1_w, "kappa": kap, "kappa_quadratique": qwk,
                "temps_fit_s": round(fit_time, 1),
            })
            print(f"  Bloc {b_idx} | {mod_name:<18} : acc={acc:.4f}  f1_macro={f1_m:.4f} ({fit_time:.1f}s)", flush=True)

        # 2. Construction instantanée et exacte des modèles de vote
        # Vote Hard
        stacked_preds = np.column_stack([preds_test["knn"], preds_test["svm"], preds_test["random_forest"]])
        pred_vhard = pd.DataFrame(stacked_preds).mode(axis=1)[0].to_numpy()
        block_predictions["vote_hard"].append(pred_vhard)
        block_predictions["_classes"]["vote_hard"] = list(C.BIN_LABELS)
        acc = accuracy_score(y_test, pred_vhard)
        bal_acc = balanced_accuracy_score(y_test, pred_vhard)
        f1_m = f1_score(y_test, pred_vhard, average="macro", zero_division=0)
        f1_w = f1_score(y_test, pred_vhard, average="weighted", zero_division=0)
        kap = cohen_kappa_score(y_test, pred_vhard)
        qwk = quadratic_weighted_kappa(y_test, pred_vhard)
        block_records.append({
            "bloc": b_idx, "modele": "vote_hard", "accuracy": acc, "balanced_acc": bal_acc,
            "f1_macro": f1_m, "f1_pondere": f1_w, "kappa": kap, "kappa_quadratique": qwk, "temps_fit_s": 0.0,
        })
        print(f"  Bloc {b_idx} | {'vote_hard':<18} : acc={acc:.4f}  f1_macro={f1_m:.4f} (ensemble)", flush=True)

        # Vote Soft uniforme
        classes = fitted["random_forest"].classes_
        proba_vsoft = (probas_test["knn"] + probas_test["svm"] + probas_test["random_forest"]) / 3.0
        pred_vsoft = classes[np.argmax(proba_vsoft, axis=1)]
        block_predictions["vote_soft"].append(proba_vsoft)
        block_predictions["_classes"]["vote_soft"] = list(classes)
        acc = accuracy_score(y_test, pred_vsoft)
        bal_acc = balanced_accuracy_score(y_test, pred_vsoft)
        f1_m = f1_score(y_test, pred_vsoft, average="macro", zero_division=0)
        f1_w = f1_score(y_test, pred_vsoft, average="weighted", zero_division=0)
        kap = cohen_kappa_score(y_test, pred_vsoft)
        qwk = quadratic_weighted_kappa(y_test, pred_vsoft)
        block_records.append({
            "bloc": b_idx, "modele": "vote_soft", "accuracy": acc, "balanced_acc": bal_acc,
            "f1_macro": f1_m, "f1_pondere": f1_w, "kappa": kap, "kappa_quadratique": qwk, "temps_fit_s": 0.0,
        })
        print(f"  Bloc {b_idx} | {'vote_soft':<18} : acc={acc:.4f}  f1_macro={f1_m:.4f} (ensemble)", flush=True)

        # Vote Soft pondéré
        w_knn, w_svm, w_rf = vote_weights
        w_tot = w_knn + w_svm + w_rf
        proba_vpond = (w_knn * probas_test["knn"] + w_svm * probas_test["svm"] + w_rf * probas_test["random_forest"]) / w_tot
        pred_vpond = classes[np.argmax(proba_vpond, axis=1)]
        block_predictions["vote_soft_pondere"].append(proba_vpond)
        block_predictions["_classes"]["vote_soft_pondere"] = list(classes)
        acc = accuracy_score(y_test, pred_vpond)
        bal_acc = balanced_accuracy_score(y_test, pred_vpond)
        f1_m = f1_score(y_test, pred_vpond, average="macro", zero_division=0)
        f1_w = f1_score(y_test, pred_vpond, average="weighted", zero_division=0)
        kap = cohen_kappa_score(y_test, pred_vpond)
        qwk = quadratic_weighted_kappa(y_test, pred_vpond)
        block_records.append({
            "bloc": b_idx, "modele": "vote_soft_pondere", "accuracy": acc, "balanced_acc": bal_acc,
            "f1_macro": f1_m, "f1_pondere": f1_w, "kappa": kap, "kappa_quadratique": qwk, "temps_fit_s": 0.0,
        })
        print(f"  Bloc {b_idx} | {'vote_soft_pondere':<18} : acc={acc:.4f}  f1_macro={f1_m:.4f} (ensemble)", flush=True)

    df_blocks = pd.DataFrame(block_records)

    # Agrégation des 6 blocs (Ensemble 6 blocs)
    agg_records = []
    for mod_name in all_model_names:
        sub = df_blocks[df_blocks["modele"] == mod_name]
        mean_acc, std_acc = sub["accuracy"].mean(), sub["accuracy"].std(ddof=1)
        mean_bal, std_bal = sub["balanced_acc"].mean(), sub["balanced_acc"].std(ddof=1)
        mean_f1m, std_f1m = sub["f1_macro"].mean(), sub["f1_macro"].std(ddof=1)
        mean_f1w, std_f1w = sub["f1_pondere"].mean(), sub["f1_pondere"].std(ddof=1)
        mean_kap, std_kap = sub["kappa"].mean(), sub["kappa"].std(ddof=1)
        mean_qwk, std_qwk = sub["kappa_quadratique"].mean(), sub["kappa_quadratique"].std(ddof=1)
        mean_time = sub["temps_fit_s"].mean()

        # Score du modèle agrégé
        if mod_name in block_predictions and isinstance(block_predictions[mod_name], list) and len(block_predictions[mod_name]) > 0:
            preds_list = block_predictions[mod_name]
            if isinstance(preds_list[0], np.ndarray) and preds_list[0].ndim == 2:
                avg_probas = np.mean(preds_list, axis=0)
                classes = np.array(block_predictions["_classes"].get(mod_name, list(C.BIN_LABELS)))
                agg_pred = classes[np.argmax(avg_probas, axis=1)]
            else:
                # Vote majoritaire simple
                stacked = np.column_stack(preds_list)
                agg_pred = pd.DataFrame(stacked).mode(axis=1)[0].to_numpy()
            agg_f1 = f1_score(y_test, agg_pred, average="macro", zero_division=0)
            agg_acc = accuracy_score(y_test, agg_pred)
        else:
            agg_f1 = mean_f1m
            agg_acc = mean_acc

        agg_records.append({
            "modele": mod_name,
            "accuracy": f"{mean_acc:.4f} ± {std_acc:.4f}",
            "balanced_acc": f"{mean_bal:.4f} ± {std_bal:.4f}",
            "f1_macro": f"{mean_f1m:.4f} ± {std_f1m:.4f}",
            "f1_pondere": f"{mean_f1w:.4f} ± {std_f1w:.4f}",
            "kappa": f"{mean_kap:.4f} ± {std_kap:.4f}",
            "kappa_quadratique": f"{mean_qwk:.4f} ± {std_qwk:.4f}",
            "f1_macro_agrege": round(agg_f1, 4),
            "acc_agrege": round(agg_acc, 4),
            "temps_fit_moyen_s": round(mean_time, 1),
        })

    df_summary = pd.DataFrame(agg_records).sort_values("f1_macro_agrege", ascending=False).reset_index(drop=True)
    csv_path = output_dir / "02_resultats_finaux.csv"
    md_path = output_dir / "02_resultats_finaux.md"
    df_summary.to_csv(csv_path, index=False)
    df_summary.to_markdown(md_path, index=False)
    print(f"\n[Phase 4] Résultats des 6 blocs et agrégat enregistrés dans {csv_path}")
    print(df_summary.to_string(index=False))

    return df_summary, block_predictions


# ==============================================================================
# PHASE 5 : BOOTSTRAP PAR BLOCS DE MOIS SUR LE TEST
# ==============================================================================
def bootstrap_month_blocks(test: pd.DataFrame, preds_dict: dict,
                           output_dir: Path, n_boot: int = 1000, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    print(f"\n--- Bootstrap par blocs de mois sur le test ({n_boot} réplications) ---")
    # Identification des 20 mois distincts du test (ex: '2025-01', '2025-02', etc.)
    test_work = test.copy()
    test_work["year_month"] = test_work["year"].astype(str) + "_" + test_work["month"].astype(str)
    month_groups = list(test_work.groupby("year_month").indices.values())
    n_months = len(month_groups)
    print(f"  Nombre de blocs de mois dans le test : {n_months} mois distincts")

    y_test = test["classe"].to_numpy()
    rng = np.random.RandomState(seed)

    boot_results = []
    # Préparation des prédictions
    mod_names = list(preds_dict.keys())

    # Pour stocker les scores de chaque itération bootstrap afin de faire des comparaisons appariées
    boot_f1_matrix = {m: np.zeros(n_boot) for m in mod_names}
    boot_acc_matrix = {m: np.zeros(n_boot) for m in mod_names}

    for b in range(n_boot):
        # Tirage avec remise parmi les 20 mois
        sampled_month_indices = rng.choice(n_months, size=n_months, replace=True)
        sample_row_indices = np.concatenate([month_groups[m_idx] for m_idx in sampled_month_indices])

        y_boot = y_test[sample_row_indices]

        for mod in mod_names:
            preds_boot = preds_dict[mod][sample_row_indices]
            f1_m = f1_score(y_boot, preds_boot, average="macro", zero_division=0)
            acc = accuracy_score(y_boot, preds_boot)
            boot_f1_matrix[mod][b] = f1_m
            boot_acc_matrix[mod][b] = acc

    # Calcul des IC à 95%
    for mod in mod_names:
        f1_arr = boot_f1_matrix[mod]
        acc_arr = boot_acc_matrix[mod]
        ci_f1_lo, ci_f1_hi = np.percentile(f1_arr, [2.5, 97.5])
        ci_acc_lo, ci_acc_hi = np.percentile(acc_arr, [2.5, 97.5])

        boot_results.append({
            "modele": mod,
            "f1_macro_mean": round(float(np.mean(f1_arr)), 4),
            "f1_macro_ic95": f"[{ci_f1_lo:.4f}, {ci_f1_hi:.4f}]",
            "accuracy_mean": round(float(np.mean(acc_arr)), 4),
            "accuracy_ic95": f"[{ci_acc_lo:.4f}, {ci_acc_hi:.4f}]",
        })

    df_boot = pd.DataFrame(boot_results)
    csv_path = output_dir / "02_bootstrap_ic95.csv"
    df_boot.to_csv(csv_path, index=False)
    print(df_boot.to_string(index=False))

    # Différences appariées par rapport au meilleur modèle
    best_mod = df_boot.sort_values("f1_macro_mean", ascending=False).iloc[0]["modele"]
    diff_records = []
    for mod in mod_names:
        if mod == best_mod:
            continue
        diff = boot_f1_matrix[best_mod] - boot_f1_matrix[mod]
        diff_lo, diff_hi = np.percentile(diff, [2.5, 97.5])
        diff_records.append({
            "comparaison": f"{best_mod} - {mod}",
            "diff_f1_moyen": round(float(np.mean(diff)), 4),
            "diff_ic95": f"[{diff_lo:.4f}, {diff_hi:.4f}]",
            "statistiquement_significatif": diff_lo > 0,
        })
    df_diff = pd.DataFrame(diff_records)
    df_diff.to_csv(output_dir / "02_comparaisons_appariees.csv", index=False)
    df_diff.to_markdown(output_dir / "02_comparaisons_appariees.md", index=False)
    print("\nComparaisons appariées :")
    print(df_diff.to_string(index=False))

    return df_boot


# ==============================================================================
# PHASE 5 : ANALYSE DES ERREURS PAR ZONE, MOIS ET DISTANCE AUX BORNES
# ==============================================================================
def analyze_errors_and_boundaries(test: pd.DataFrame, best_model_preds: np.ndarray,
                                  output_dir: Path, fig_dir: Path) -> dict:
    print("\n--- Analyse d'erreurs (zones, mois, proximité bornes) ---")
    test_eval = test.copy()
    test_eval["pred"] = best_model_preds
    test_eval["correct"] = (test_eval["classe"] == test_eval["pred"])

    # Bornes équi-largeur calées sur le train : [14.33, 27.74]
    b1, b2 = 14.33, 27.74
    # Distance minimale à l'une des deux bornes
    dist_b1 = np.abs(test_eval["t2m_target"] - b1)
    dist_b2 = np.abs(test_eval["t2m_target"] - b2)
    test_eval["min_dist_borne"] = np.minimum(dist_b1, dist_b2)
    test_eval["proche_borne_1C"] = test_eval["min_dist_borne"] <= 1.0

    errors_df = test_eval[~test_eval["correct"]]
    part_erreurs_proches = len(errors_df[errors_df["proche_borne_1C"]]) / len(errors_df)
    print(f"  Total erreurs : {len(errors_df):,} sur {len(test_eval):,} ({len(errors_df)/len(test_eval):.1%})")
    print(f"  Part des erreurs situées à moins de 1.0 °C d'une borne : {part_erreurs_proches:.1%}")

    # 1. Erreur par zone géographique
    # Tell : lat >= 35.5, Hauts Plateaux : 34.0 <= lat < 35.5, Sahara : lat < 34.0
    def assign_zone(lat):
        if lat >= 35.5:
            return "Tell (Nord)"
        elif lat >= 34.0:
            return "Hauts Plateaux"
        else:
            return "Sahara (Sud)"

    test_eval["zone"] = test_eval["latitude"].apply(assign_zone)
    zone_stats = test_eval.groupby("zone").agg(
        n=("correct", "count"),
        accuracy=("correct", "mean"),
    ).reset_index()
    zone_stats["accuracy"] = zone_stats["accuracy"].round(4)
    zone_stats.to_csv(output_dir / "02_erreur_par_zone.csv", index=False)
    zone_stats.to_markdown(output_dir / "02_erreur_par_zone.md", index=False)

    # 2. Erreur par mois calendaire
    month_stats = test_eval.groupby("month").agg(
        n=("correct", "count"),
        accuracy=("correct", "mean"),
    ).reset_index()
    month_stats["accuracy"] = month_stats["accuracy"].round(4)
    month_stats.to_csv(output_dir / "02_erreur_par_mois.csv", index=False)
    month_stats.to_markdown(output_dir / "02_erreur_par_mois.md", index=False)

    # 3. Figure : distribution des distances aux bornes pour les erreurs vs succès
    plt.figure(figsize=(8, 5))
    plt.hist(test_eval[test_eval["correct"]]["min_dist_borne"], bins=40, density=True, alpha=0.5, label="Prédictions correctes")
    plt.hist(errors_df["min_dist_borne"], bins=40, density=True, alpha=0.6, color="red", label="Erreurs de classification")
    plt.axvline(1.0, color="black", linestyle="--", label="Seuil 1.0 °C")
    plt.xlabel("Distance à la borne de classe la plus proche (°C)")
    plt.ylabel("Densité")
    plt.title("Distribution de la distance aux bornes de décision")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "02_erreur_distance_bornes.png", dpi=200)
    plt.close()

    return {
        "part_erreurs_proches_1C": round(float(part_erreurs_proches), 4),
        "zone_stats": zone_stats.to_dict(orient="records"),
        "month_stats": month_stats.to_dict(orient="records"),
    }


# ==============================================================================
# PHASE 5 : IMPORTANCE PAR PERMUTATION GROUPÉE
# ==============================================================================
def run_permutation_importance(train: pd.DataFrame, cv: P.RollingOriginTemporalSplit,
                               output_dir: Path, fig_dir: Path) -> pd.DataFrame:
    print("\n--- Importance par permutation (simple et groupée) ---")
    features = S.sync_features(train)

    # Sur le dernier pli de validation (2024) pour avoir un modèle entraîné sur 2015..2023
    for tr, va, y in cv.split(train):
        if y == 2024:
            break

    rf = RandomForestClassifier(n_estimators=150, max_depth=15, min_samples_leaf=2,
                                random_state=C.RANDOM_STATE, n_jobs=-1)
    rf.fit(tr[features], tr["classe"])

    # Permutation importance sur la validation
    perm = permutation_importance(rf, va[features], va["classe"], scoring="f1_macro",
                                  n_repeats=5, random_state=C.RANDOM_STATE, n_jobs=-1)

    imp_df = pd.DataFrame({
        "feature": features,
        "importance_permutation_mean": perm.importances_mean,
        "importance_permutation_std": perm.importances_std,
        "importance_gini": rf.feature_importances_,
    }).sort_values("importance_permutation_mean", ascending=False).reset_index(drop=True)

    csv_path = output_dir / "02_importance_variables.csv"
    imp_df.to_csv(csv_path, index=False)
    imp_df.to_markdown(output_dir / "02_importance_variables.md", index=False)

    # Permutation groupée des variables radiatives corrélées (ssr, str, rnet)
    rad_vars = [v for v in ["ssr", "str", "rnet"] if v in features]
    if rad_vars:
        va_shuffled = va[features].copy()
        # Mélange conjoint des colonnes radiatives pour casser leur relation avec la cible sans rompre leur colinéarité interne
        perm_idx = np.random.RandomState(C.RANDOM_STATE).permutation(len(va_shuffled))
        for rv in rad_vars:
            va_shuffled[rv] = va_shuffled[rv].iloc[perm_idx].to_numpy()
        pred_shuff = rf.predict(va_shuffled)
        base_f1 = f1_score(va["classe"], rf.predict(va[features]), average="macro")
        drop_f1 = base_f1 - f1_score(va["classe"], pred_shuff, average="macro")
        print(f"  Chute de F1 macro par permutation groupée du bloc radiatif ({rad_vars}) : -{drop_f1:.4f}")

    # Figure
    plt.figure(figsize=(9, 6))
    plt.barh(imp_df["feature"][::-1], imp_df["importance_permutation_mean"][::-1],
             xerr=imp_df["importance_permutation_std"][::-1], capsize=3, color="steelblue")
    plt.xlabel("Baisse de F1 Macro moyen par permutation")
    plt.title("Importance des variables par permutation (validation 2024)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "02_importance_permutation.png", dpi=200)
    plt.close()

    return imp_df


# ==============================================================================
# PHASE 5 : EXPÉRIENCES D'ABLATION
# ==============================================================================
def run_ablations(train: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    print("\n--- Expériences d'ablation systématique ---")
    features_full = S.sync_features(train)

    ablation_sets = {
        "Complet (14 features)": features_full,
        "Sans 'year'": [f for f in features_full if f != "year"],
        "Sans dérivées physiques ('wind_speed', 'rnet')": [f for f in features_full if f not in ["wind_speed", "rnet"]],
        "Sans transformations log (tp/e bruts si dispo)": [f for f in features_full if not f.endswith("_log")],
    }

    # Sous-échantillon pour comparaison équitable rapide
    tr_sub = train.sample(n=60_000, random_state=C.RANDOM_STATE)
    y_tr = tr_sub["classe"]
    y_te = test["classe"]

    records = []
    for abl_name, feat_sub in ablation_sets.items():
        # Test avec Random Forest et SVM
        rf = RandomForestClassifier(n_estimators=150, max_depth=15, min_samples_leaf=2, random_state=C.RANDOM_STATE, n_jobs=-1)
        rf.fit(tr_sub[feat_sub], y_tr)
        preds_rf = rf.predict(test[feat_sub])

        pipe_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4.0, gamma="scale", random_state=C.RANDOM_STATE))
        pipe_svm.fit(tr_sub[feat_sub], y_tr)
        preds_svm = pipe_svm.predict(test[feat_sub])

        f1_rf = f1_score(y_te, preds_rf, average="macro", zero_division=0)
        f1_svm = f1_score(y_te, preds_svm, average="macro", zero_division=0)

        records.append({
            "ablation": abl_name,
            "n_features": len(feat_sub),
            "rf_f1_macro": round(f1_rf, 4),
            "svm_f1_macro": round(f1_svm, 4),
        })
        print(f"  {abl_name:<45} : RF F1={f1_rf:.4f} | SVM F1={f1_svm:.4f}")

    df_abl = pd.DataFrame(records)
    df_abl.to_csv(output_dir / "02_ablations.csv", index=False)
    df_abl.to_markdown(output_dir / "02_ablations.md", index=False)
    return df_abl


# ==============================================================================
# PHASE 5 : CALIBRATION PROBABILISTE DU VOTE SOUPLE
# ==============================================================================
def calibrate_and_evaluate_probabilities(train: pd.DataFrame, test: pd.DataFrame,
                                        output_dir: Path, fig_dir: Path) -> dict:
    print("\n--- Calibration probabiliste du Vote Souple ---")
    features = S.sync_features(train)
    tr_sub = train.sample(n=15_000, random_state=C.RANDOM_STATE)

    models = get_tuned_models()
    vote_soft = models["vote_soft"]
    vote_soft.fit(tr_sub[features], tr_sub["classe"])

    # Probabilités brutes
    probs_raw = vote_soft.predict_proba(test[features])
    y_test_bin = pd.get_dummies(test["classe"])[vote_soft.classes_].to_numpy()

    # Brier score moyen sur les 3 classes
    brier_raw = np.mean([brier_score_loss(y_test_bin[:, i], probs_raw[:, i]) for i in range(3)])
    loss_raw = log_loss(y_test_bin, probs_raw)

    # Calibration sigmoïde (Platt)
    vote_soft_unfit = get_tuned_models()["vote_soft"]
    cal_clf = CalibratedClassifierCV(estimator=vote_soft_unfit, method="sigmoid", cv=2)
    cal_clf.fit(tr_sub[features], tr_sub["classe"])
    probs_cal = cal_clf.predict_proba(test[features])

    brier_cal = np.mean([brier_score_loss(y_test_bin[:, i], probs_cal[:, i]) for i in range(3)])
    loss_cal = log_loss(y_test_bin, probs_cal)

    print(f"  Vote Souple Brut       : Brier={brier_raw:.4f} | Log-Loss={loss_raw:.4f}")
    print(f"  Vote Souple Calibré    : Brier={brier_cal:.4f} | Log-Loss={loss_cal:.4f}")

    res = {
        "brier_raw": round(float(brier_raw), 4),
        "log_loss_raw": round(float(loss_raw), 4),
        "brier_calibrated": round(float(brier_cal), 4),
        "log_loss_calibrated": round(float(loss_cal), 4),
    }

    # Figure : Courbe de fiabilité par classe
    plt.figure(figsize=(7, 6))
    for i, cl in enumerate(vote_soft.classes_):
        prob_true, prob_pred = calibration_curve(y_test_bin[:, i], probs_raw[:, i], n_bins=10)
        plt.plot(prob_pred, prob_true, marker="o", label=f"Classe {cl}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Parfaitement calibré")
    plt.xlabel("Probabilité moyenne prédite")
    plt.ylabel("Fraction de positifs observés")
    plt.title("Courbe de fiabilité (Vote Souple)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "02_calibration_fiabilite.png", dpi=200)
    plt.close()

    return res


def measure_fit_times(train: pd.DataFrame, sizes: tuple[int, ...] = (30_000, 60_000)) -> pd.DataFrame:
    """Mesure le temps d'ajustement à 30k et 60k et extrapole vers 107k / 642k."""
    features = S.sync_features(train)
    models = get_tuned_models(proba_svm=False)
    # SVM avec probability=True mesuré à part (beaucoup plus lent)
    rows = []
    for n in sizes:
        sub = train.sample(n=n, random_state=C.RANDOM_STATE)
        X, y = sub[features], sub["classe"]
        for name in ["knn", "svm", "random_forest", "adaboost"]:
            model = models[name]
            t0 = time.perf_counter()
            model.fit(X, y)
            dur = time.perf_counter() - t0
            rows.append({"n_train": n, "modele": name, "probability": False, "temps_fit_s": round(dur, 2)})
            print(f"  fit {name:<14} n={n:>6,}  {dur:.1f}s", flush=True)
        svm_p = get_tuned_models(proba_svm=True)["svm"]
        t0 = time.perf_counter()
        svm_p.fit(X, y)
        dur = time.perf_counter() - t0
        rows.append({"n_train": n, "modele": "svm", "probability": True, "temps_fit_s": round(dur, 2)})
        print(f"  fit svm+proba      n={n:>6,}  {dur:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    extra = []
    for (modele, proba), grp in df.groupby(["modele", "probability"]):
        grp = grp.sort_values("n_train")
        if len(grp) < 2:
            continue
        n1, n2 = grp["n_train"].to_numpy()
        t1, t2 = grp["temps_fit_s"].to_numpy()
        # Extrapolation puissance : t ~ a * n^p
        p = np.log(max(t2, 1e-6) / max(t1, 1e-6)) / np.log(n2 / n1)
        a = t2 / (n2 ** p)
        extra.append({
            "modele": modele,
            "probability": proba,
            "exposant_approx": round(float(p), 2),
            "t_107k_s": round(float(a * (107_020 ** p)), 1),
            "t_642k_s": round(float(a * (642_120 ** p)), 1),
        })
    df_extra = pd.DataFrame(extra)
    out = C.DIR_TABLES / "02_temps_ajustement.csv"
    df.to_csv(out, index=False)
    df_extra.to_csv(C.DIR_TABLES / "02_temps_extrapolation.csv", index=False)
    print("Extrapolation (ordre de grandeur, pas une garantie) :")
    print(df_extra.to_string(index=False), flush=True)
    return df


def run_learning_curves(train: pd.DataFrame, output_dir: Path, fig_dir: Path,
                        svm_max: int = 30_000) -> pd.DataFrame:
    """Courbes d'apprentissage sur le pli 2024 (train < 2024, val = 2024)."""
    print("\n--- Courbes d'apprentissage (val 2024) ---", flush=True)
    features = S.sync_features(train)
    tr_full = train[train["year"] < 2024].reset_index(drop=True)
    va = train[train["year"] == 2024].reset_index(drop=True)
    sizes = [25_000, 50_000, 100_000, 200_000, 400_000, len(tr_full)]
    models_factory = get_tuned_models(proba_svm=False)

    records = []
    for n in sizes:
        n_eff = min(n, len(tr_full))
        # échantillon stratifié
        sub_idx = []
        for cl, grp in tr_full.groupby("classe", observed=False):
            n_cl = max(1, int(round(len(grp) * n_eff / len(tr_full))))
            sub_idx.extend(grp.sample(n=min(n_cl, len(grp)), random_state=C.RANDOM_STATE).index)
        tr = tr_full.loc[sub_idx].sample(frac=1.0, random_state=C.RANDOM_STATE).iloc[:n_eff]
        y_va = va["classe"]
        for name in ["knn", "random_forest", "adaboost"]:
            t0 = time.perf_counter()
            clf = models_factory[name]
            clf.fit(tr[features], tr["classe"])
            pred = clf.predict(va[features])
            dur = time.perf_counter() - t0
            f1 = f1_score(y_va, pred, average="macro", zero_division=0)
            acc = accuracy_score(y_va, pred)
            records.append({"n_train": n_eff, "modele": name, "f1_macro": f1, "accuracy": acc, "temps_s": round(dur, 1)})
            print(f"  n={n_eff:>7,} {name:<14} F1={f1:.4f} acc={acc:.4f} ({dur:.1f}s)", flush=True)
        if n_eff <= svm_max:
            t0 = time.perf_counter()
            clf = models_factory["svm"]
            clf.fit(tr[features], tr["classe"])
            pred = clf.predict(va[features])
            dur = time.perf_counter() - t0
            f1 = f1_score(y_va, pred, average="macro", zero_division=0)
            acc = accuracy_score(y_va, pred)
            records.append({"n_train": n_eff, "modele": "svm", "f1_macro": f1, "accuracy": acc, "temps_s": round(dur, 1)})
            print(f"  n={n_eff:>7,} {'svm':<14} F1={f1:.4f} acc={acc:.4f} ({dur:.1f}s)", flush=True)
        else:
            print(f"  n={n_eff:>7,} svm ignoré (plafond {svm_max:,} lignes)", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "02_courbes_apprentissage.csv", index=False)
    df.to_markdown(output_dir / "02_courbes_apprentissage.md", index=False)
    plt.figure(figsize=(8, 5))
    for name, grp in df.groupby("modele"):
        g = grp.sort_values("n_train")
        plt.plot(g["n_train"], g["f1_macro"], marker="o", label=name)
    plt.xlabel("Taille du train (pli < 2024)")
    plt.ylabel("F1 macro (validation 2024)")
    plt.title("Courbes d'apprentissage")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "02_courbes_apprentissage.png", dpi=200)
    plt.close()
    return df


def save_confusion_and_reports(test: pd.DataFrame, preds_dict: dict, output_dir: Path, fig_dir: Path) -> None:
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    names = list(preds_dict.keys())
    for i, name in enumerate(names[:8]):
        pred = preds_dict[name]
        cm = confusion_matrix(test["classe"], pred, labels=C.BIN_LABELS, normalize="true")
        cm_raw = confusion_matrix(test["classe"], pred, labels=C.BIN_LABELS)
        pd.DataFrame(cm_raw, index=C.BIN_LABELS, columns=C.BIN_LABELS).to_csv(
            output_dir / f"02_confusion_{name}.csv"
        )
        report = classification_report(test["classe"], pred, labels=C.BIN_LABELS, zero_division=0, output_dict=True)
        for cl in C.BIN_LABELS:
            rows.append({
                "modele": name,
                "classe": cl,
                "precision": report[cl]["precision"],
                "rappel": report[cl]["recall"],
                "f1": report[cl]["f1-score"],
                "support": report[cl]["support"],
            })
        ax = axes[i]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3), C.BIN_LABELS, rotation=45)
        ax.set_yticks(range(3), C.BIN_LABELS)
        ax.set_title(name)
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{cm[r, c]:.2f}", ha="center", va="center", fontsize=8)
    for j in range(len(names), 8):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "02_matrices_confusion_tous.png", dpi=200)
    plt.close()
    pd.DataFrame(rows).to_csv(output_dir / "02_rapport_par_classe.csv", index=False)


def evaluate_hgb_hors_sujet(train: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier

    features = S.sync_features(train)
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=C.RANDOM_STATE)
    t0 = time.perf_counter()
    clf.fit(train[features], train["classe"])
    dur = time.perf_counter() - t0
    pred = clf.predict(test[features])
    res = {
        "modele": "hgb_hors_sujet",
        "accuracy": float(accuracy_score(test["classe"], pred)),
        "balanced_acc": float(balanced_accuracy_score(test["classe"], pred)),
        "f1_macro": float(f1_score(test["classe"], pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(test["classe"], pred)),
        "temps_fit_s": round(dur, 1),
    }
    pd.DataFrame([res]).to_csv(output_dir / "02_hgb_hors_sujet.csv", index=False)
    print(f"  [hors sujet] HistGBClassifier acc={res['accuracy']:.4f} F1={res['f1_macro']:.4f} ({dur:.1f}s)")
    return res
