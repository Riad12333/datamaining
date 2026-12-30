"""Pipeline complet reproductible de l'Étape 3 (Phases 1 à 5).

Usage :
    python scripts/run_etape3_complet.py
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import etape3_phase2 as p2
from src import etape3_phase3 as p3
from src import etape3_phase4 as p4
from src import etape3_plots_p1 as plots1
from src import etape3_redraw_12 as r12
from src import etape3_tuning as p1


def main() -> None:
    t_total = time.perf_counter()

    # Phase 1 : Réglage sur 2015 et 2021
    t0 = time.perf_counter()
    df, X_all, _ = p1.load_standardized_abc()
    p1.tune_kmeans(df, X_all)
    p1.tune_agnes(df, X_all)
    p1.tune_dbscan(df, X_all)
    p1.tune_ae_kmeans(df, X_all)
    plots1.generate_all_phase1_plots()
    print(f"[Phase 1] Réglage terminé en {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 2 : Comparaison 4 algorithmes x 4 modes ACP x 2 années
    t0 = time.perf_counter()
    df2 = p2.run_phase2_comparison()
    print(f"[Phase 2] Comparaison ACP terminée en {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 3 : Sélection argumentée et robustesse LOMO
    t0 = time.perf_counter()
    df3, _ = p3.run_phase3_selection(df2)
    winner = df3[df3["eligible"]].sort_values("rang_moyen").iloc[0]
    chosen_algo = str(winner["algo"])
    chosen_mode = str(winner["mode_acp"])
    print(f"[Phase 3] Gagnant : {chosen_algo} ({chosen_mode}) en {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 4 : Évolution 2015-2025 (A vs A+B+C, Vue 1 vs Vue 2)
    t0 = time.perf_counter()
    p4.run_phase4_evolution(chosen_algo=chosen_algo, chosen_mode_acp=chosen_mode)
    print(f"[Phase 4] Évolution 2015-2025 terminée en {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 5 : Redessin des figures Étapes 1 & 2 depuis CSV
    redrawn = r12.redraw_step1_and_step2_report_figures()
    print(f"[Phase 5] Figures Étapes 1 & 2 redessinées : {redrawn}", flush=True)
    print(f"[TOTAL] Pipeline Étape 3 terminé en {time.perf_counter() - t_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
