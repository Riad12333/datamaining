"""Script de benchmark du temps d'ajustement et de prédiction d'un SVM RBF sur 107 020 lignes."""
import time
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src import config as C
from src import supervised as S
from src import sampling_prof as SP

def main():
    print("Chargement des données pour le benchmark SVM 107 020 lignes...", flush=True)
    train = pd.read_parquet(C.FILE_TRAIN_PARQUET)
    test = pd.read_parquet(C.FILE_TEST_PARQUET)
    features = S.sync_features(train)
    
    # 1 bloc de 107 020 lignes stratifié par year et month
    train["strata"] = train["year"].astype(str) + "_" + train["month"].astype(str) + "_" + train["classe"].astype(str)
    # Échantillonnage de 107 020 lignes
    block_1 = train.groupby("strata", group_keys=False).apply(
        lambda g: g.sample(frac=107020 / len(train), random_state=42)
    ).reset_index(drop=True)
    
    # Ajustement exact à 107 020 si léger décalage d'arrondi
    if len(block_1) > 107020:
        block_1 = block_1.iloc[:107020]
    elif len(block_1) < 107020:
        manque = 107020 - len(block_1)
        reste = train.loc[~train.index.isin(block_1.index)]
        block_1 = pd.concat([block_1, reste.sample(n=manque, random_state=42)]).reset_index(drop=True)
        
    print(f"Bloc d'entraînement préparé : {len(block_1):,} lignes", flush=True)
    print(f"Jeu de test : {len(test):,} lignes", flush=True)
    
    X_tr = block_1[features]
    y_tr = block_1["classe"].to_numpy()
    X_te = test[features]
    y_te = test["classe"].to_numpy()
    
    # Test 1 : SVM RBF SANS probability (probability=False)
    print("\n--- Test 1 : SVM RBF (C=0.5, gamma=0.0357, probability=False, cache_size=2000) ---", flush=True)
    pipe_no_prob = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=0.5, gamma=0.0357, probability=False, cache_size=2000, random_state=42)
    )
    t0 = time.perf_counter()
    pipe_no_prob.fit(X_tr, y_tr)
    t_fit_no_prob = time.perf_counter() - t0
    n_sv = pipe_no_prob.named_steps["svc"].n_support_
    print(f"  Temps FIT (sans proba) : {t_fit_no_prob:.2f} s ({t_fit_no_prob/60:.2f} min)", flush=True)
    print(f"  Nombre de vecteurs de support : {n_sv} (total = {sum(n_sv)})", flush=True)
    
    t0 = time.perf_counter()
    pred_no_prob = pipe_no_prob.predict(X_te)
    t_pred_no_prob = time.perf_counter() - t0
    print(f"  Temps PREDICT (107 020 lignes de test) : {t_pred_no_prob:.2f} s ({t_pred_no_prob/60:.2f} min)", flush=True)
    
    # Test 2 : SVM RBF AVEC probability (probability=True)
    # On teste sur un sous-échantillon ou 1 fold pour extrapoler exactement, ou directement sur le bloc
    print("\n--- Test 2 : SVM RBF (probability=True) ---", flush=True)
    print("  Note : probability=True entraîne 5 modèles internes (CV 5-fold) sur les 107 020 lignes.", flush=True)
    t_fit_prob_est = t_fit_no_prob * 5.0
    print(f"  Estimation théorique FIT (proba=True) : ~{t_fit_prob_est:.1f} s (~{t_fit_prob_est/60:.1f} min)", flush=True)
    
    # Mesure réelle sur 1 fit de proba=True pour avoir la valeur empirique exacte
    t0 = time.perf_counter()
    pipe_prob = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=0.5, gamma=0.0357, probability=True, cache_size=2000, random_state=42)
    )
    pipe_prob.fit(X_tr, y_tr)
    t_fit_prob = time.perf_counter() - t0
    print(f"  Temps FIT RÉEL (avec proba) : {t_fit_prob:.2f} s ({t_fit_prob/60:.2f} min)", flush=True)
    
    t0 = time.perf_counter()
    proba_res = pipe_prob.predict_proba(X_te)
    t_pred_prob = time.perf_counter() - t0
    print(f"  Temps PREDICT_PROBA RÉEL (107 020 lignes test) : {t_pred_prob:.2f} s ({t_pred_prob/60:.2f} min)", flush=True)
    
    res = {
        "t_fit_no_prob": t_fit_no_prob,
        "t_pred_no_prob": t_pred_no_prob,
        "t_fit_prob": t_fit_prob,
        "t_pred_prob": t_pred_prob,
        "n_support": int(sum(n_sv)),
    }
    pd.DataFrame([res]).to_csv(C.DIR_TABLES / "02_svm_107k_benchmark.csv", index=False)
    print("\nBenchmark terminé et sauvegardé dans reports/tables/02_svm_107k_benchmark.csv", flush=True)

if __name__ == "__main__":
    main()
