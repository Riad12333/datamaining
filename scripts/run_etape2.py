"""Point d'entrée CLI unique pour exécuter l'ensemble de l'Étape 2 (supervisé).

Usage :
    python -m scripts.run_etape2 --phase all
    python -m scripts.run_etape2 --phase baselines
    python -m scripts.run_etape2 --phase timing
    python -m scripts.run_etape2 --phase tuning
    python -m scripts.run_etape2 --phase vote
    python -m scripts.run_etape2 --phase imbalance
    python -m scripts.run_etape2 --phase final
    python -m scripts.run_etape2 --phase analysis
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src import baselines as B
from src import config as C
from src import evaluation as E
from src import imbalance as I
from src import protocol as P
from src import runlog
from src import supervised as S
from src import tuning as T


def _load_data():
    train = pd.read_parquet(getattr(C, "FILE_TRAIN_PARQUET", C.DATA_PROCESSED / "train.parquet"))
    test = pd.read_parquet(getattr(C, "FILE_TEST_PARQUET", C.DATA_PROCESSED / "test.parquet"))
    return train, test


def _preds_1d_from_block_preds(block_preds: dict, test: pd.DataFrame) -> dict:
    classes_map = block_preds.get("_classes", {})
    preds_1d = {}
    for m_name, val in block_preds.items():
        if m_name.startswith("_"):
            continue
        if isinstance(val, list) and len(val) > 0:
            if isinstance(val[0], np.ndarray) and val[0].ndim == 2:
                avg_p = np.mean(val, axis=0)
                classes = np.array(classes_map.get(m_name, list(C.BIN_LABELS)))
                preds_1d[m_name] = classes[np.argmax(avg_p, axis=1)]
            else:
                stacked = np.column_stack(val) if isinstance(val[0], np.ndarray) else np.array(val)
                if stacked.ndim == 2:
                    preds_1d[m_name] = pd.DataFrame(stacked).mode(axis=1)[0].to_numpy()
                else:
                    preds_1d[m_name] = val[0]
        elif isinstance(val, np.ndarray):
            preds_1d[m_name] = val
    return preds_1d


def main():
    parser = argparse.ArgumentParser(description="Exécution de l'Étape 2 supervisée.")
    parser.add_argument(
        "--phase",
        choices=["all", "baselines", "timing", "tuning", "vote", "imbalance", "final", "analysis"],
        default="all",
    )
    parser.add_argument("--max-minutes", type=int, default=90, help="Budget temps indicatif en minutes")
    parser.add_argument("--cap", type=int, default=100000, help="Plafond par bloc d'entraînement")
    parser.add_argument("--force-tuning", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    deadline = t_start + args.max_minutes * 60
    print(f"=== Lancement Étape 2 (Phase: {args.phase}, Budget: {args.max_minutes} min, cap={args.cap}) ===")
    print("Versions :", json.dumps(runlog.library_versions()))

    train, test = _load_data()
    output_dir = C.DIR_TABLES
    fig_dir = C.FIGURES
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ancien = output_dir / "02_comparaison_modeles.csv"
    cible_ancien = output_dir / "02_comparaison_modeles_ANCIEN.csv"
    if ancien.exists() and not cible_ancien.exists():
        pd.read_csv(ancien).to_csv(cible_ancien, index=False)

    remaining = lambda: (deadline - time.perf_counter()) / 60

    if args.phase in ["all", "baselines"]:
        print("\n>>> [PHASE 0] Baselines...")
        t0 = time.perf_counter()
        df_b = B.compute_baselines(train, test, output_dir)
        runlog.append_run("0_baselines", "tous", "test_unique", {}, {"n": len(df_b)}, time.perf_counter() - t0)

    if args.phase in ["all", "timing"]:
        print("\n>>> [TIMING] Ajustement 30k puis 60k + extrapolation...")
        t0 = time.perf_counter()
        E.measure_fit_times(train)
        runlog.append_run("timing", "tous", "subsample", {"n": [30000, 60000]}, {}, time.perf_counter() - t0)

    if args.phase in ["all", "tuning"]:
        print("\n>>> [PHASE 1-2] Reconstruction 1-SE + (optionnel) retuning...")
        t0 = time.perf_counter()
        if args.force_tuning:
            T.run_all_tuning(train, output_dir, fig_dir, max_train_samples=30_000)
        else:
            T.rebuild_from_existing_csvs(output_dir, fig_dir)
        runlog.append_run("2_tuning", "tous", "rolling_origin", {}, {}, time.perf_counter() - t0)

    if args.phase in ["all", "vote"]:
        print("\n>>> [PHASE 2b] Tuning du vote (hard / soft / pondéré)...")
        t0 = time.perf_counter()
        params_path = C.ROOT / "src" / "best_params.json"
        if not params_path.exists():
            T.rebuild_from_existing_csvs(output_dir, fig_dir)
        tuned = json.loads(params_path.read_text(encoding="utf-8"))
        cv = P.RollingOriginTemporalSplit(max_train_samples=8_000)
        vote = T.tune_vote(train, cv, tuned, output_dir)
        tuned["vote"] = vote
        T.write_best_params(tuned)
        T.write_hyperparams_markdown(tuned, output_dir)
        runlog.append_run("2_vote", "vote", "rolling_origin_15k", vote, {}, time.perf_counter() - t0)

    if args.phase in ["all", "imbalance"]:
        print("\n>>> [PHASE 3] Déséquilibre (under / over / combinaison)...")
        t0 = time.perf_counter()
        budget = max(5.0, remaining())
        I.evaluate_imbalance_strategies(
            train, output_dir, fig_dir, max_train_samples=15_000, max_minutes=budget
        )
        runlog.append_run("3_imbalance", "rf_svm_knn_ada", "rolling_origin_15k", {}, {}, time.perf_counter() - t0)

    block_preds = None
    if args.phase in ["all", "final"]:
        print("\n>>> [PHASE 4] 6 blocs disjoints (cap={})...".format(args.cap))
        t0 = time.perf_counter()
        blocks = P.partition_train_blocks(train, n_blocks=6, cap=args.cap)
        check = P.verify_blocks_integrity(train, blocks)
        print(f"  Vérification : disjoint={check['disjoint']}, tailles={check['sizes']}, "
              f"max_diff_prop={check['max_proportion_diff']}")
        (output_dir / "02_blocs_verification.json").write_text(
            json.dumps(check, indent=2), encoding="utf-8"
        )
        df_summary, block_preds = E.evaluate_blocks(train, test, blocks, output_dir)
        runlog.append_run("4_final", "tous", f"6blocs_cap{args.cap}", check, {}, time.perf_counter() - t0)

    if args.phase in ["all", "analysis", "final"]:
        print("\n>>> [PHASE 5] Bootstrap, erreurs, permutation, ablations, calibration...")
        t0 = time.perf_counter()
        cv = P.RollingOriginTemporalSplit(max_train_samples=60_000)

        if block_preds is None:
            models = E.get_tuned_models()
            n_sub = min(60_000, len(train))
            tr_sub = train.sample(n=n_sub, random_state=C.RANDOM_STATE)
            feats = S.sync_features(train)
            block_preds = {}
            for m_name, mod in models.items():
                print(f"  fit fallback {m_name} sur {n_sub:,} lignes...")
                mod.fit(tr_sub[feats], tr_sub["classe"])
                block_preds[m_name] = mod.predict(test[feats])

        preds_1d = _preds_1d_from_block_preds(block_preds, test)
        if preds_1d:
            E.bootstrap_month_blocks(test, preds_1d, output_dir, n_boot=1000)
            E.save_confusion_and_reports(test, preds_1d, output_dir, fig_dir)
            best_name = max(
                preds_1d,
                key=lambda m: __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
                    test["classe"], preds_1d[m], average="macro", zero_division=0
                ),
            )
            print(f"  Meilleur modèle (F1 macro test, pour analyse d'erreurs) : {best_name}")
            E.analyze_errors_and_boundaries(test, preds_1d[best_name], output_dir, fig_dir)

        E.run_permutation_importance(train, cv, output_dir, fig_dir)
        E.run_ablations(train, test, output_dir)
        E.calibrate_and_evaluate_probabilities(train, test, output_dir, fig_dir)
        E.evaluate_hgb_hors_sujet(train, test, output_dir)
        if remaining() > 8:
            E.run_learning_curves(train, output_dir, fig_dir, svm_max=30_000)
        else:
            print("[budget] courbes d'apprentissage reportées (moins de 8 min restantes)")
        runlog.append_run("5_analysis", "tous", "test_unique+val2024", {}, {}, time.perf_counter() - t0)

    dur_tot = (time.perf_counter() - t_start) / 60
    print(f"\n=== Étape 2 phase={args.phase} terminée en {dur_tot:.1f} minutes ===")


if __name__ == "__main__":
    main()
