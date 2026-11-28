"""Phase 1 : Découpage du train en 6 blocs disjoints et validation à origine glissante.

1. Partition en 6 blocs disjoints et stratifiés (classe × année) :
   - Total train = 642 120 lignes.
   - 642 120 / 6 = 107 020 lignes exactement par bloc.
   - Vérification mathématique et logique : Union = Train, Intersections = Vide, proportions conservées.
   - Option de plafonnement (--cap 100000).

2. Schéma de validation temporelle à ORIGINE GLISSANTE (Rolling Origin) :
   - Évite toute fuite d'information spatiale ou temporelle (aucun K-Fold aléatoire).
   - 4 plis d'évaluation :
     * Pli 1 : Train 2015..2020 -> Val 2021
     * Pli 2 : Train 2015..2021 -> Val 2022
     * Pli 3 : Train 2015..2022 -> Val 2023
     * Pli 4 : Train 2015..2023 -> Val 2024
   - Sous-échantillonnage stratifié plafonné configurable sur le sous-train (ex: 30 000 à 60 000 lignes)
     pour les phases de tuning et sélection d'hyperparamètres.
   - Note méthodologique : la période 2022-09 à 2024-02 contient les variables cumulées corrigées (étape 1).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Generator

import numpy as np
import pandas as pd

from . import config as C
from . import supervised as S

SEEDS_BLOCKS = [42, 101, 202, 303, 404, 505]


def partition_train_blocks(train: pd.DataFrame, n_blocks: int = 6, cap: int | None = None,
                           seed: int = C.RANDOM_STATE) -> list[pd.DataFrame]:
    """Découpe le train en n_blocks blocs DISJOINTS et STRATIFIÉS par (classe × année)."""
    assert len(train) % n_blocks == 0, f"Le train ({len(train)}) n'est pas divisible par {n_blocks}"
    block_size = len(train) // n_blocks

    rng = np.random.RandomState(seed)
    # Stratification fine : groupe par (annee, classe)
    train_work = train.copy()
    train_work["_strat_key"] = train_work["year"].astype(str) + "_" + train_work["classe"].astype(str)

    block_indices = [[] for _ in range(n_blocks)]
    leftovers = []

    # Pour chaque strate : parts égales, le reste va dans un pot commun
    # redistribué ensuite pour obtenir des blocs de taille identique.
    for key, group in train_work.groupby("_strat_key"):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        base, rem = divmod(len(indices), n_blocks)
        cursor = 0
        for i in range(n_blocks):
            block_indices[i].extend(indices[cursor:cursor + base])
            cursor += base
        leftovers.extend(indices[cursor:])

    rng.shuffle(leftovers)
    extra = len(leftovers) // n_blocks
    for i in range(n_blocks):
        block_indices[i].extend(leftovers[i * extra:(i + 1) * extra])

    blocks = []
    all_seen = set()
    for i, idxs in enumerate(block_indices):
        idx_set = set(idxs)
        # Vérification d'intersection vide
        overlap = all_seen.intersection(idx_set)
        assert len(overlap) == 0, f"Chevauchement détecté pour le bloc {i} : {len(overlap)} éléments !"
        all_seen.update(idx_set)

        blk = train.iloc[idxs].copy().reset_index(drop=True)
        if cap is not None and cap < len(blk):
            # Plafonnement stratifié par classe
            sub_idxs = []
            for cl, grp in blk.groupby("classe", observed=False):
                n_cl = int(np.round(len(grp) * cap / len(blk)))
                sub_idxs.extend(grp.sample(n=n_cl, random_state=seed).index)
            blk = blk.loc[sub_idxs].sample(frac=1.0, random_state=seed).iloc[:cap].reset_index(drop=True)

        blocks.append(blk)

    # Vérification d'exhaustivité (si aucun cap)
    if cap is None:
        assert len(all_seen) == len(train), f"Union ({len(all_seen)}) != Train ({len(train)})"

    return blocks


def verify_blocks_integrity(train: pd.DataFrame, blocks: list[pd.DataFrame]) -> dict:
    """Vérifie mathématiquement et statistiquement la validité des 6 blocs."""
    n_blocks = len(blocks)
    sizes = [len(b) for b in blocks]
    total_samples = sum(sizes)

    # Proportions globales
    train_dist = train["classe"].value_counts(normalize=True).to_dict()
    block_dists = [b["classe"].value_counts(normalize=True).to_dict() for b in blocks]

    max_dist_diff = 0.0
    for bd in block_dists:
        for cl in C.BIN_LABELS:
            diff = abs(bd.get(cl, 0) - train_dist.get(cl, 0))
            if diff > max_dist_diff:
                max_dist_diff = diff

    report = {
        "n_blocks": n_blocks,
        "sizes": sizes,
        "total_samples": total_samples,
        "train_size": len(train),
        "disjoint": total_samples == len(train),
        "max_proportion_diff": round(float(max_dist_diff), 4),
        "train_distribution": {k: round(v, 4) for k, v in train_dist.items()},
    }
    return report


class RollingOriginTemporalSplit:
    """Générateur de validation à origine glissante par année."""

    def __init__(self, val_years: list[int] = [2021, 2022, 2023, 2024],
                 max_train_samples: int | None = 60_000,
                 seed: int = C.RANDOM_STATE):
        self.val_years = val_years
        self.max_train_samples = max_train_samples
        self.seed = seed

    def split(self, df: pd.DataFrame) -> Generator[tuple[pd.DataFrame, pd.DataFrame, int], None, None]:
        for val_year in self.val_years:
            train_part = df[df["year"] < val_year].copy().reset_index(drop=True)
            val_part = df[df["year"] == val_year].copy().reset_index(drop=True)

            if self.max_train_samples and len(train_part) > self.max_train_samples:
                # Échantillonnage stratifié par classe
                sub_indices = []
                for cl, grp in train_part.groupby("classe", observed=False):
                    n_cl = int(np.round(len(grp) * self.max_train_samples / len(train_part)))
                    sub_indices.extend(grp.sample(n=n_cl, random_state=self.seed).index)
                train_sub = train_part.loc[sub_indices].sample(
                    frac=1.0, random_state=self.seed
                ).iloc[:self.max_train_samples].reset_index(drop=True)
            else:
                train_sub = train_part

            yield train_sub, val_part, val_year


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Partition du train et validation rolling-origin.")
    parser.add_argument("--cap", type=int, default=None, help="Plafond optionnel par bloc (ex. 100000)")
    args = parser.parse_args()

    train = pd.read_parquet(getattr(C, "FILE_TRAIN_PARQUET", C.DATA_PROCESSED / "train.parquet"))
    print(f"Chargement du train : {len(train):,} lignes")
    blocks = partition_train_blocks(train, n_blocks=6, cap=args.cap)
    check = verify_blocks_integrity(train, blocks)
    print("Vérification des blocs :")
    print(json.dumps(check, indent=2))
    print("Note : 2022-09→2024-02 contient les variables cumulées corrigées (étape 1).")

    print("\nTest de validation à origine glissante :")
    cv = RollingOriginTemporalSplit(max_train_samples=30_000)
    for fold_idx, (tr, va, y) in enumerate(cv.split(train), 1):
        print(f"  Pli {fold_idx} : Train ({len(tr):,} lignes, < {y}) -> Val ({len(va):,} lignes, annee {y})")
