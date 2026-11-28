"""Journal d'exécution reproductible pour l'étape 2."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config as C

RUNLOG = C.DIR_TABLES / "02_runlog.csv"


def library_versions() -> dict:
    import sklearn
    import pandas as pd
    import numpy as np

    versions = {
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    try:
        import imblearn
        versions["imblearn"] = imblearn.__version__
    except ImportError:
        versions["imblearn"] = None
    try:
        import optuna
        versions["optuna"] = optuna.__version__
    except ImportError:
        versions["optuna"] = None
    return versions


def append_run(
    phase: str,
    modele: str,
    protocole: str,
    params: dict | str,
    metrics: dict | None,
    duree_s: float,
    notes: str = "",
    path: Path | None = None,
) -> None:
    path = path or RUNLOG
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase,
        "modele": modele,
        "protocole": protocole,
        "params": json.dumps(params, ensure_ascii=False, default=str) if not isinstance(params, str) else params,
        "duree_s": round(float(duree_s), 2),
        "notes": notes,
        "versions": json.dumps(library_versions()),
    }
    if metrics:
        for k, v in metrics.items():
            row[k] = v
    df = pd.DataFrame([row])
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)
