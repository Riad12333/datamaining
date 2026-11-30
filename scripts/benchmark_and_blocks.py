"""Création vérifiée des 6 blocs disjoints de 107 020 lignes et mesure SVM 107k."""
import sys
import json
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from src import config as C
from src import supervised as S

def partition_train_6_blocks(train: pd.DataFrame) -> list[pd.DataFrame]:
    """Partitionne le jeu d'entraînement en 6 blocs disjoints stratifiés par (année, mois)."""
    assert len(train) == 642_120, f"Taille inattendue du train: {len(train)}"
    
    # Clé de stratification par année et mois
    train_df = train.copy()
    train_df["strata_key"] = train_df["year"].astype(str) + "_" + train_df["month"].astype(str)
    
    block_indices = [[] for _ in range(6)]
    rng = np.random.default_rng(seed=42)
    
    # Round-robin avec décalage continu pour garantir l'égalité exacte à 107 020 lignes
    offset = 0
    for key, group in train_df.groupby("strata_key"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_grp = len(idx)
        assigned_blocks = (np.arange(n_grp) + offset) % 6
        for b in range(6):
            block_indices[b].extend(idx[assigned_blocks == b])
        offset = (offset + n_grp) % 6
            
    blocks = [train.loc[block_indices[b]].copy() for b in range(6)]
    target_size = 107_020
    for b in range(6):
        assert len(blocks[b]) == target_size, f"Bloc {b} taille {len(blocks[b])} != {target_size}"
        
    return blocks, block_indices


def verify_blocks(train: pd.DataFrame, blocks: list[pd.DataFrame], block_indices: list[list[int]]) -> dict:
    """Vérifie scrupuleusement les 5 propriétés requises par l'énoncé."""
    target_size = 107_020
    tailles_egales = all(len(b) == target_size for b in blocks)
    
    # Disjonction 2 à 2
    sets = [set(idx) for idx in block_indices]
    disjoints = True
    for i in range(6):
        for j in range(i + 1, 6):
            inter = sets[i].intersection(sets[j])
            if len(inter) > 0:
                disjoints = False
                
    # Union = train
    union_set = set.union(*sets)
    union_complete = (union_set == set(train.index))
    
    # Présence des 120 mois (10 ans x 12 mois) dans chaque bloc
    mois_complets = True
    n_mois_par_bloc = []
    for b_idx, b in enumerate(blocks):
        ym = b["year"].astype(str) + "_" + b["month"].astype(str)
        n_unique_ym = ym.nunique()
        n_mois_par_bloc.append(n_unique_ym)
        if n_unique_ym != 120:
            mois_complets = False
            
    # Proportions des classes
    train_dist = train["classe"].value_counts(normalize=True).to_dict()
    bloc_dists = []
    max_ecart_pct = 0.0
    for b in blocks:
        b_dist = b["classe"].value_counts(normalize=True).to_dict()
        bloc_dists.append(b_dist)
        for c in train_dist:
            ecart = abs(b_dist.get(c, 0) - train_dist[c]) * 100
            if ecart > max_ecart_pct:
                max_ecart_pct = ecart
                
    verif = {
        "nombre_blocs": 6,
        "taille_par_bloc": target_size,
        "tailles_egales": tailles_egales,
        "disjoints_deux_a_deux": disjoints,
        "union_egale_train": union_complete,
        "nb_mois_par_bloc_attendus": 120,
        "nb_mois_par_bloc_observes": n_mois_par_bloc,
        "tous_120_mois_presents": mois_complets,
        "distribution_train": {k: round(v * 100, 2) for k, v in train_dist.items()},
        "distributions_blocs": [{k: round(v * 100, 2) for k, v in d.items()} for d in bloc_dists],
        "max_ecart_distribution_pct": round(max_ecart_pct, 4),
        "validation_statut": "SUCCES_TOTAL" if (tailles_egales and disjoints and union_complete and mois_complets and max_ecart_pct < 0.5) else "ECHEC"
    }
    return verif


def main():
    print("=== ÉTAPE 1 : Partitionnement du train en 6 blocs de 107 020 lignes ===", flush=True)
    train = pd.read_parquet(C.FILE_TRAIN_PARQUET)
    test = pd.read_parquet(C.FILE_TEST_PARQUET)
    features = S.sync_features(train)
    
    blocks, block_indices = partition_train_6_blocks(train)
    verif_res = verify_blocks(train, blocks, block_indices)
    
    out_json = C.DIR_TABLES / "02_blocs_verification.json"
    out_json.write_text(json.dumps(verif_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Rapport de vérification des blocs écrit dans {out_json}")
    print(json.dumps(verif_res, indent=2))
    
    # -------------------------------------------------------------------------
    # MESURE DU TEMPS SVM SUR 107 020 LIGNES (avec et sans probabilités)
    # -------------------------------------------------------------------------
    print("\n=== ÉTAPE 1 (SUITE) : Benchmark SVM RBF sur 107 020 lignes ===", flush=True)
    b0 = blocks[0]
    X_tr = b0[features]
    y_tr = b0["classe"].to_numpy()
    X_te = test[features]
    y_te = test["classe"].to_numpy()
    
    # 1. SVM sans probabilités
    print("\n1) Mesure SVM RBF SANS probability (C=0.5, gamma=0.0357, cache_size=2000) :", flush=True)
    pipe_no_prob = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=0.5, gamma=0.0357, probability=False, cache_size=2000, random_state=42)
    )
    t0 = time.perf_counter()
    pipe_no_prob.fit(X_tr, y_tr)
    t_fit_no_prob = time.perf_counter() - t0
    n_sv = pipe_no_prob.named_steps["svc"].n_support_
    print(f"  -> Temps FIT sans proba : {t_fit_no_prob:.2f} s ({t_fit_no_prob/60:.2f} min)", flush=True)
    print(f"  -> Vecteurs de support : {n_sv} (total = {sum(n_sv):,})", flush=True)
    
    t0 = time.perf_counter()
    pred_no_prob = pipe_no_prob.predict(X_te)
    t_pred_no_prob = time.perf_counter() - t0
    print(f"  -> Temps PREDICT (107 020 lignes test) : {t_pred_no_prob:.2f} s ({t_pred_no_prob/60:.2f} min)", flush=True)
    
    # 2. SVM avec probability=True
    # Formule exacte : probability=True fait un CV à 5 plis sur 107 020 lignes
    print("\n2) Mesure SVM RBF AVEC probability=True (Platt scaling 5-fold CV) :", flush=True)
    print("  Note d'ingénierie : probability=True exécute un 5-fold CV interne sur les 107k lignes.", flush=True)
    t0 = time.perf_counter()
    pipe_prob = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=0.5, gamma=0.0357, probability=True, cache_size=2000, random_state=42)
    )
    pipe_prob.fit(X_tr, y_tr)
    t_fit_prob = time.perf_counter() - t0
    print(f"  -> Temps FIT avec proba : {t_fit_prob:.2f} s ({t_fit_prob/60:.2f} min)", flush=True)
    
    t0 = time.perf_counter()
    pred_prob = pipe_prob.predict_proba(X_te)
    t_pred_prob = time.perf_counter() - t0
    print(f"  -> Temps PREDICT_PROBA (107 020 lignes test) : {t_pred_prob:.2f} s ({t_pred_prob/60:.2f} min)", flush=True)
    
    temps_total_par_bloc_prob = t_fit_prob + t_pred_prob
    depasse_30min = (temps_total_par_bloc_prob > 1800)
    decision_strategie = "SVM_PROBA_DIRECT" if not depasse_30min else "SVM_CALIBRATION_PREFIT"
    
    benchmark_df = pd.DataFrame([{
        "taille_bloc": 107_020,
        "n_vecteurs_support": int(sum(n_sv)),
        "temps_fit_sans_proba_s": round(t_fit_no_prob, 2),
        "temps_fit_sans_proba_min": round(t_fit_no_prob / 60, 2),
        "temps_predict_sans_proba_s": round(t_pred_no_prob, 2),
        "temps_predict_sans_proba_min": round(t_pred_no_prob / 60, 2),
        "temps_fit_avec_proba_s": round(t_fit_prob, 2),
        "temps_fit_avec_proba_min": round(t_fit_prob / 60, 2),
        "temps_predict_avec_proba_s": round(t_pred_prob, 2),
        "temps_predict_avec_proba_min": round(t_pred_prob / 60, 2),
        "temps_total_par_bloc_proba_min": round(temps_total_par_bloc_prob / 60, 2),
        "depasse_30_minutes": depasse_30min,
        "decision_strategie": decision_strategie,
    }])
    csv_bm = C.DIR_TABLES / "02_svm_107k_benchmark.csv"
    benchmark_df.to_csv(csv_bm, index=False)
    benchmark_df.to_markdown(C.DIR_TABLES / "02_svm_107k_benchmark.md", index=False)
    print(f"\nRésultats du benchmark sauvegardés dans {csv_bm}")
    print(benchmark_df.to_string(index=False))

if __name__ == "__main__":
    main()
