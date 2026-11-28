"""Phase 0 : Calcul des baselines et références solides pour l'Étape 2.

Baselines calculées sur le jeu de test (107 020 lignes, 2025-2026) :
1. Classe majoritaire (DummyClassifier) : prédit toujours la classe la plus fréquente du train ("tempere").
2. Persistance : classe de la température à 2 m du mois courant (t2m), discrétisée avec les bornes du train.
   (t2m(M) n'est PAS une variable explicative fournie aux modèles, uniquement une référence métier).
3. Climatologie : moyenne historique de t2m(M+1) pour chaque couple (latitude, longitude) et chaque mois calendaire (1..12)
   calculée sur le TRAIN, puis discrétisée avec les bornes du train.
4. Régression puis discrétisation : modèle HistGradientBoostingRegressor entraîné sur le train pour prédire
   t2m_target continue, puis discrétisation via les bornes équi-largeur du train.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

from . import config as C
from . import supervised as S


def compute_baselines(train: pd.DataFrame | None = None,
                      test: pd.DataFrame | None = None,
                      output_dir: Path | None = None) -> pd.DataFrame:
    if train is None:
        train = pd.read_parquet(getattr(C, "FILE_TRAIN_PARQUET", C.DATA_PROCESSED / "train.parquet"))
    if test is None:
        test = pd.read_parquet(getattr(C, "FILE_TEST_PARQUET", C.DATA_PROCESSED / "test.parquet"))

    output_dir = output_dir or C.DIR_TABLES
    output_dir.mkdir(parents=True, exist_ok=True)

    edges, shown = S.equal_width_edges(train["t2m_target"])
    y_test = test["classe"]
    features = S.sync_features(train)

    results = []

    # 1. Classe majoritaire
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train[features], train["classe"])
    pred_maj = dummy.predict(test[features])
    dur_maj = time.perf_counter() - t0
    results.append({
        "reference": "Classe majoritaire (tempéré)",
        "type": "Statistique",
        "accuracy": accuracy_score(y_test, pred_maj),
        "balanced_acc": balanced_accuracy_score(y_test, pred_maj),
        "f1_macro": f1_score(y_test, pred_maj, average="macro", zero_division=0),
        "f1_pondere": f1_score(y_test, pred_maj, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_test, pred_maj),
        "temps_s": round(dur_maj, 2),
    })

    # 2. Persistance : classe de t2m(M)
    t0 = time.perf_counter()
    pred_pers = S.discretize(test["t2m"], edges)
    dur_pers = time.perf_counter() - t0
    results.append({
        "reference": "Persistance t2m(M)",
        "type": "Physique / Métier",
        "accuracy": accuracy_score(y_test, pred_pers),
        "balanced_acc": balanced_accuracy_score(y_test, pred_pers),
        "f1_macro": f1_score(y_test, pred_pers, average="macro", zero_division=0),
        "f1_pondere": f1_score(y_test, pred_pers, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_test, pred_pers),
        "temps_s": round(dur_pers, 2),
    })

    # 3. Climatologie locale par point de grille et mois calendaire
    t0 = time.perf_counter()
    # Climatologie calculée strictement sur le train : moyenne de t2m_target pour (lat, lon, month)
    clim_map = train.groupby(["latitude", "longitude", "month"])["t2m_target"].mean().reset_index()
    clim_map = clim_map.rename(columns={"t2m_target": "t2m_target_clim"})
    # Moyenne mensuelle globale du train en cas de point manquant
    global_clim = train.groupby("month")["t2m_target"].mean().to_dict()

    merged_test = pd.merge(test, clim_map, on=["latitude", "longitude", "month"], how="left")
    missing_mask = merged_test["t2m_target_clim"].isna()
    if missing_mask.any():
        merged_test.loc[missing_mask, "t2m_target_clim"] = merged_test.loc[missing_mask, "month"].map(global_clim)

    pred_clim_cont = merged_test["t2m_target_clim"]
    pred_clim = S.discretize(pred_clim_cont, edges)
    dur_clim = time.perf_counter() - t0
    results.append({
        "reference": "Climatologie (moyenne spatio-mensuelle train)",
        "type": "Climatologique",
        "accuracy": accuracy_score(y_test, pred_clim),
        "balanced_acc": balanced_accuracy_score(y_test, pred_clim),
        "f1_macro": f1_score(y_test, pred_clim, average="macro", zero_division=0),
        "f1_pondere": f1_score(y_test, pred_clim, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_test, pred_clim),
        "temps_s": round(dur_clim, 2),
    })

    # 4. Régression HistGradientBoosting puis discrétisation
    t0 = time.perf_counter()
    reg = HistGradientBoostingRegressor(max_iter=150, random_state=C.RANDOM_STATE)
    reg.fit(train[features], train["t2m_target"])
    pred_reg_cont = reg.predict(test[features])
    pred_reg = S.discretize(pd.Series(pred_reg_cont), edges)
    dur_reg = time.perf_counter() - t0
    results.append({
        "reference": "Régression HistGB + Discrétisation",
        "type": "Modèle régressif",
        "accuracy": accuracy_score(y_test, pred_reg),
        "balanced_acc": balanced_accuracy_score(y_test, pred_reg),
        "f1_macro": f1_score(y_test, pred_reg, average="macro", zero_division=0),
        "f1_pondere": f1_score(y_test, pred_reg, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_test, pred_reg),
        "temps_s": round(dur_reg, 2),
    })

    df_res = pd.DataFrame(results)

    csv_path = output_dir / "02_baselines.csv"
    md_path = output_dir / "02_baselines.md"
    df_res.to_csv(csv_path, index=False)
    df_res.to_markdown(md_path, index=False)
    print(f"[Phase 0] Baselines enregistrées dans {csv_path} et {md_path}")
    print(df_res.to_string(index=False))
    return df_res


if __name__ == "__main__":
    compute_baselines()
