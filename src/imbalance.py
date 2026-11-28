"""Phase 3 : Expérience contrôlée sur le traitement du déséquilibre des classes.

Contexte :
Proportions du jeu d'entraînement :
- Froid : 17.8 % (classe minoritaire)
- Tempéré : 43.3 % (classe majoritaire)
- Chaud : 38.9 %
Rapport de déséquilibre majoritaire / minoritaire ≈ 2.44.

Règle de décision méthodologique fixée A PRIORI :
Un traitement de rééquilibrage n'est adopté en production finale QUE SI :
  1. Le F1 macro moyen sur les 4 plis temporels augmente de plus de 1 erreur standard (> +1 SE).
  2. Le rappel (recall) spécifique de la classe minoritaire 'froid' augmente de plus de 1 erreur standard.
  3. L'accuracy globale ne subit pas une dégradation de plus de 1.0 point (< -0.010).
Dans le cas contraire, la stratégie 'aucune' (référence empirique sans perturbation spatio-temporelle)
est formellement retenue et justifiée.

Stratégies comparées (sur pli train uniquement, jamais sur validation/test) :
1. aucune (Baseline)
2. class_weight='balanced' (pénalisation des coûts d'erreur sans modification des effectifs)
3. RandomUnderSampler (sous-échantillonnage aléatoire)
4. RandomOverSampler (sur-échantillonnage aléatoire)
5. TomekLinks (nettoyage des frontières de décision)
6. SMOTE (interpolation k-plus-proches voisins)
7. ADASYN (génération adaptative axée sur les zones difficiles)
8. SMOTETomek (combinaison SMOTE + Tomek links)
9. Prior Correction / Seuil (ajustement bayésien des probabilités a priori)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from . import protocol as P
from . import supervised as S


def quadratic_weighted_kappa(y_true, y_pred, labels=C.BIN_LABELS) -> float:
    """Calcule le Cohen's Kappa quadratique pondéré (pour classes ordinales froid < tempere < chaud)."""
    return cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")


def evaluate_imbalance_strategies(train: pd.DataFrame | None = None,
                                  output_dir: Path | None = None,
                                  fig_dir: Path | None = None,
                                  max_train_samples: int = 30_000,
                                  max_minutes: float | None = None) -> pd.DataFrame:
    if train is None:
        train = pd.read_parquet(getattr(C, "FILE_TRAIN_PARQUET", C.DATA_PROCESSED / "train.parquet"))

    output_dir = output_dir or C.DIR_TABLES
    fig_dir = fig_dir or C.FIGURES
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = S.sync_features(train)
    cv = P.RollingOriginTemporalSplit(max_train_samples=max_train_samples)

    # Définition des stratégies
    strategies = {
        "aucune": None,
        "class_weight": "class_weight",
        "RandomUnderSampler": RandomUnderSampler(random_state=C.RANDOM_STATE),
        "RandomOverSampler": RandomOverSampler(random_state=C.RANDOM_STATE),
        "TomekLinks": TomekLinks(n_jobs=-1),
        "SMOTE": SMOTE(random_state=C.RANDOM_STATE),
        "ADASYN": ADASYN(random_state=C.RANDOM_STATE),
        "SMOTETomek": SMOTETomek(random_state=C.RANDOM_STATE),
        "prior_correction": "prior_correction",
    }

    # Modèles pivots à évaluer
    models_to_test = {
        "random_forest": lambda cw: RandomForestClassifier(n_estimators=150, max_depth=15, min_samples_leaf=2,
                                                           class_weight="balanced" if cw else None,
                                                           random_state=C.RANDOM_STATE, n_jobs=-1),
        "svm": lambda cw: SVC(kernel="rbf", C=4.0, gamma="scale", class_weight="balanced" if cw else None,
                              cache_size=1000, random_state=C.RANDOM_STATE),
        "knn": lambda cw: KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1),
        "adaboost": lambda cw: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                                                  n_estimators=200, learning_rate=0.3, random_state=C.RANDOM_STATE),
    }

    results = []
    t_budget0 = time.perf_counter()

    print("\n--- Expérience contrôlée sur le déséquilibre des classes ---")
    print("Règle a priori : retenir un rééquilibrage SSI ΔF1-macro > +1 SE ET Δrappel_froid > +1 SE "
          "ET Δaccuracy > -0.010 ; sinon conserver « aucune ».")
    for mod_name, mod_factory in models_to_test.items():
        if max_minutes is not None and (time.perf_counter() - t_budget0) / 60 > max_minutes:
            print(f"[budget] arrêt : {max_minutes} min dépassées avant {mod_name}")
            break
        print(f"\nEvaluation pour {mod_name} :")
        for strat_name, sampler in strategies.items():
            if strat_name == "class_weight" and mod_name == "knn":
                # KNeighborsClassifier.fit n'accepte pas class_weight ni sample_weight utile
                continue
            if strat_name == "prior_correction" and mod_name in ["svm", "knn", "adaboost"]:
                # Réservé aux modèles fournissant des probabilités calibrées facilement
                continue

            if max_minutes is not None and (time.perf_counter() - t_budget0) / 60 > max_minutes:
                print(f"[budget] arrêt : {max_minutes} min dépassées avant {mod_name}/{strat_name}")
                break
            fold_metrics = []
            for tr, va, y in cv.split(train):
                X_tr, y_tr = tr[features], tr["classe"]
                X_va, y_va = va[features], va["classe"]

                # Construction du pipeline
                is_cw = (strat_name == "class_weight")
                base_clf = mod_factory(is_cw)

                if sampler is None or is_cw:
                    pipe = ImbPipeline([("scaler", StandardScaler()), ("clf", base_clf)])
                elif strat_name == "prior_correction":
                    # Ajustement par dé-pondération des log-odds a priori
                    pipe = ImbPipeline([("scaler", StandardScaler()), ("clf", base_clf)])
                else:
                    pipe = ImbPipeline([("scaler", StandardScaler()), ("sampler", sampler), ("clf", base_clf)])

                try:
                    if strat_name == "class_weight" and mod_name == "adaboost":
                        sw = compute_sample_weight("balanced", y_tr)
                        pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
                    else:
                        pipe.fit(X_tr, y_tr)
                except TypeError:
                    try:
                        pipe.fit(X_tr, y_tr)
                    except Exception as e:
                        print(f"    Echec sur pli pour {strat_name} ({e})")
                        continue
                except Exception as e:
                    print(f"    Echec sur pli pour {strat_name} ({e})")
                    continue

                if strat_name == "prior_correction" and hasattr(pipe, "predict_proba"):
                    probs = pipe.predict_proba(X_va)
                    # Dé-biaisage par les fréquences a priori du train
                    priors = tr["classe"].value_counts(normalize=True).loc[pipe.classes_].to_numpy()
                    adj_probs = probs / priors
                    adj_probs /= adj_probs.sum(axis=1, keepdims=True)
                    preds = pipe.classes_[np.argmax(adj_probs, axis=1)]
                else:
                    preds = pipe.predict(X_va)

                fold_metrics.append({
                    "acc": accuracy_score(y_va, preds),
                    "bal_acc": balanced_accuracy_score(y_va, preds),
                    "f1_macro": f1_score(y_va, preds, average="macro", zero_division=0),
                    "recall_froid": recall_score(y_va, preds, labels=["froid"], average="macro", zero_division=0),
                    "prec_froid": precision_score(y_va, preds, labels=["froid"], average="macro", zero_division=0),
                    "qwk": quadratic_weighted_kappa(y_va, preds),
                })

            if not fold_metrics:
                continue

            df_fm = pd.DataFrame(fold_metrics)
            mean_f1 = df_fm["f1_macro"].mean()
            se_f1 = df_fm["f1_macro"].std(ddof=1) / np.sqrt(len(df_fm))
            mean_rec_froid = df_fm["recall_froid"].mean()
            mean_acc = df_fm["acc"].mean()
            mean_qwk = df_fm["qwk"].mean()

            results.append({
                "modele": mod_name,
                "strategie": strat_name,
                "accuracy": round(mean_acc, 4),
                "balanced_acc": round(df_fm["bal_acc"].mean(), 4),
                "f1_macro": round(mean_f1, 4),
                "f1_macro_se": round(se_f1, 4),
                "rappel_froid": round(mean_rec_froid, 4),
                "precision_froid": round(df_fm["prec_froid"].mean(), 4),
                "kappa_quadratique": round(mean_qwk, 4),
            })
            print(f"  {mod_name:<13} | {strat_name:<20} : F1={mean_f1:.4f}±{se_f1:.4f} | Rec_froid={mean_rec_froid:.4f} | Acc={mean_acc:.4f}", flush=True)

    df_res = pd.DataFrame(results)
    csv_path = output_dir / "02_desequilibre_comparaison.csv"
    md_path = output_dir / "02_desequilibre_comparaison.md"
    if not df_res.empty:
        df_res.to_csv(csv_path, index=False)
        df_res.to_markdown(md_path, index=False)
        _write_imbalance_decision(df_res, output_dir)

    # Figure récapitulative
    plt.figure(figsize=(10, 6))
    for mod_name, grp in df_res.groupby("modele"):
        plt.scatter(grp["rappel_froid"], grp["f1_macro"], s=80, label=mod_name)
        for _, r in grp.iterrows():
            if r["strategie"] in ["aucune", "SMOTE", "class_weight", "RandomUnderSampler"]:
                plt.annotate(f"{r['strategie']}", (r["rappel_froid"], r["f1_macro"]), fontsize=8, alpha=0.8)
    plt.xlabel("Rappel de la classe minoritaire 'froid'")
    plt.ylabel("F1 Macro moyen (validation temporelle)")
    plt.title("Impact des stratégies de rééquilibrage : F1 Macro vs Rappel Froid")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = fig_dir / "02_desequilibre_comparaison.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()

    # Démonstration Isolation Forest (Détection d'anomalies - hors protocole)
    run_anomaly_detection_demo(train, features)

    return df_res


def run_anomaly_detection_demo(train: pd.DataFrame, features: list[str]) -> None:
    """Démontre empiriquement pourquoi la détection d'anomalies n'est pas adaptée."""
    print("\n[Démonstration] Évaluation de la détection d'anomalies (Isolation Forest) :")
    sub = train.sample(n=30_000, random_state=C.RANDOM_STATE)
    iso = IsolationForest(contamination=0.178, random_state=C.RANDOM_STATE, n_jobs=-1)
    iso.fit(sub[features])
    preds = iso.predict(sub[features])
    # -1 = anomalie, 1 = normal
    pred_anom = (preds == -1)
    true_froid = (sub["classe"] == "froid")

    prec = precision_score(true_froid, pred_anom, zero_division=0)
    rec = recall_score(true_froid, pred_anom, zero_division=0)
    print(f"  Isolation Forest configuré avec contamination=17.8% (taille de la classe froide) :")
    print(f"  Précision sur la classe froide : {prec:.1%} | Rappel : {rec:.1%}")
    print("  Conclusion : La classe froide (17.8%) est un régime climatique régulier et prévisible (hiver), "
          "et non une anomalie ou un artefact statistique. Les algorithmes de détection d'anomalies "
          "sont inadaptés et détruisent l'information spatio-temporelle.")


def _write_imbalance_decision(df_res: pd.DataFrame, output_dir: Path) -> None:
    """Applique la règle a priori par modèle et écrit la décision."""
    lines = [
        "# Décision sur le déséquilibre (règle écrite a priori)",
        "",
        "Adopter un traitement **seulement si** pour un modèle :",
        "1. F1 macro moyen augmente de plus de 1 erreur standard des plis ;",
        "2. le rappel de `froid` augmente de plus de 1 SE ;",
        "3. l'accuracy ne baisse pas de plus de 1,0 point.",
        "",
    ]
    retained = {}
    for mod, grp in df_res.groupby("modele"):
        base = grp[grp["strategie"] == "aucune"]
        if base.empty:
            lines.append(f"- **{mod}** : pas de référence « aucune » mesurée.")
            retained[mod] = "aucune (référence absente)"
            continue
        b = base.iloc[0]
        chosen = "aucune"
        chosen_row = b
        for _, r in grp.iterrows():
            if r["strategie"] == "aucune":
                continue
            d_f1 = r["f1_macro"] - b["f1_macro"]
            d_rec = r["rappel_froid"] - b["rappel_froid"]
            d_acc = r["accuracy"] - b["accuracy"]
            se = max(float(r.get("f1_macro_se", 0) or 0), float(b.get("f1_macro_se", 0) or 0))
            ok = (d_f1 > se) and (d_rec > se) and (d_acc > -0.010)
            lines.append(
                f"- {mod} / {r['strategie']}: ΔF1={d_f1:+.4f} (SE≈{se:.4f}), "
                f"Δrappel_froid={d_rec:+.4f}, Δacc={d_acc:+.4f} → "
                f"{'éligible' if ok else 'rejeté'}"
            )
            if ok and r["f1_macro"] > chosen_row["f1_macro"]:
                chosen = r["strategie"]
                chosen_row = r
        retained[mod] = chosen
        lines.append(f"- **Décision {mod} : `{chosen}`**")
        lines.append("")
    (output_dir / "02_desequilibre_decision.md").write_text("\n".join(lines), encoding="utf-8")
    json.dumps(retained)
    (output_dir / "02_desequilibre_retenu.json").write_text(
        json.dumps(retained, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Décisions déséquilibre :", retained)


if __name__ == "__main__":
    evaluate_imbalance_strategies()
