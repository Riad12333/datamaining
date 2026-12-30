# Prédiction de la classe de température à 2 m — Algérie

Projet de Data Mining (USTHB / FI / IASD — M2 SII 2026-2027).

Chaîne complète sur les réanalyses **ERA5-Land, moyennes mensuelles**, Algérie,
2015 → dernière année complète : analyse et prétraitement, classification
supervisée de la température à 2 m du mois suivant, puis clustering année par
année.

## Structure

```
data/raw/         NetCDF téléchargé du CDS
data/processed/   tables nettoyées et agrégées (parquet)
notebooks/        01_analyse_pretraitement · 02_supervise · 03_clustering
src/              config · download · preprocessing · supervised · clustering
reports/figures/  figures exportées
```

## Installation

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Données

Zone, période, variables et résolution sont dans `src/config.py`.

Avec une clé Copernicus CDS dans `~/.cdsapirc` :

```bash
python -m src.download
```

Sans clé, un jeu de substitution de **structure identique** (même grille 0.1°,
mêmes 12 variables, mêmes unités, NaN hors terres, saisonnalité et tendance de
réchauffement) permet de faire tourner toute la chaîne :

```bash
python -m src.download --synthetic
```

## Chaîne complète

```bash
python -m src.download --synthetic   # ou sans l'option, avec une clé CDS
python -m src.preprocessing
python -m src.supervised
python -m src.clustering
```

---

## Étape 1 — Analyse et prétraitement

`src/preprocessing.py` · `notebooks/01_analyse_pretraitement.ipynb`

**Réduction spatiale.** `coarsen(latitude=2, longitude=2).mean()` agrège la
grille par blocs 2×2 (4 pixels) : 0.1° → 0.2°. `boundary="trim"` écarte les lignes et
colonnes en trop plutôt que de former un bloc partiel. La moyenne de xarray
ignore les NaN : un bloc à cheval sur la côte garde la moyenne de ses points
terrestres, un bloc entièrement en mer reste NaN.

**Valeurs manquantes.** `missing_report` classe chaque point de grille selon son
taux de NaN sur `t2m` : `terre`, `partiel`, ou `hors_terre` (> 99 % de NaN — mer
ou hors domaine ERA5-Land). `drop_sea_points` écarte les points hors terre et
interpole les trous isolés le long de la série de chaque point.

**Unités.** Toutes les conversions sont idempotentes : relancer le script ne
convertit pas deux fois.

| variables | de | vers |
|---|---|---|
| `t2m`, `d2m` | K | °C |
| `slhf`, `ssr`, `str`, `sshf` | J m⁻² (cumul journalier) | W m⁻² |
| `ro`, `e`, `tp` | m | mm/jour |
| `sp` | Pa | hPa |

**Exploration.** Distributions des 12 variables, cycle saisonnier, matrice de
corrélation, tendance de la moyenne annuelle.

Sortie : `data/processed/era5_clean.parquet`.

## Étape 2 — Apprentissage supervisé

`src/supervised.py` · `src/baselines.py` · `src/protocol.py` · `src/tuning.py` · `src/imbalance.py` · `src/evaluation.py` · `notebooks/02_supervise.ipynb`

**Instances** : 14 variables explicatives effectives issues de l'Étape 1 :
- Variables d'état et flux : `d2m`, `ssr`, `str`, `u10`, `v10`, `sp` ;
- Dérivées physiques : `wind_speed` ($\sqrt{u_{10}^2 + v_{10}^2}$), `rnet` (`ssr + str`), `tp_log` ($\log(1+\text{tp})$) et `e_log` ($\log(1-\text{e})$) ;
- Calendrier : `year`, `month`, `month_sin`, `month_cos`.
*(Élimination sur le train de `slhf` colinéaire à 100% avec `e`, et `ro` quasi-nul et colinéaire à 97.6% avec `tp`).*

**Cible** : `t2m` du **mois suivant ($M+1$)**, décalée par point de grille.
Discrétisée en 3 classes de **même largeur** calées sur le Train seul : $[0.91, 14.33, 27.74, 41.16]\,°C$ (`froid` / `tempere` / `chaud`).

**Split chronologique et prévention des fuites** :
- Train : 2015–2024 (642 120 lignes), Test : 2025–2026 (107 020 lignes).
- Le jeu de test est strictement réservé à l'évaluation finale et n'intervient dans aucune décision méthodologique.
- Réglage des hyperparamètres par **validation à origine glissante par années** (*Rolling-Origin Temporal Split* 2021..2024 sur 4 plis).

**Méthodologie rigoureuse** :
1. **Baselines solides** : Classe majoritaire (Acc=0.4139), Persistance $t_{2m}(M)$ (Acc=0.7355), Régression HistGB discrétisée (Acc=0.8966), et **Climatologie locale mensuelle train (Acc=0.9349, F1=0.9233)** qui domine tous les modèles supervisés.
2. **Couverture intégrale du train en 6 blocs disjoints** : 6 blocs stratifiés (classe $\times$ année) de 100 000 lignes chacun couvrent 600 000 lignes du train et fournissent des scores en moyenne $\pm$ écart-type.
3. **Réglage selon la règle 1-SE** : KNN ($k=101$, manhattan, pondéré par distance), SVM RBF ($C=0.5, \gamma=0.025$), Random Forest (`depth=10`, `leaf=4`), AdaBoost (`depth=3`, `lr=0.3`, `n_est=50`), Vote souple pondéré [1, 2, 3].
4. **Étude contrôlée du déséquilibre** : 9 stratégies comparées sous règle d'acceptation a priori stricte (> 1 SE) ; décision finale : `aucune` méthode adoptée (préservation de la cohérence physique spatio-temporelle, Isolation Forest prouvant la régularité climatique de la classe froide).
5. **Résultats test** : SVM RBF (Acc=0.8920, F1=0.8720), Vote souple pondéré (Acc=0.8906, F1=0.8685), KNN (Acc=0.8888, F1=0.8680), AdaBoost (Acc=0.8838, F1=0.8630), RF (Acc=0.8834, F1=0.8609).
6. **Évaluation avancée** : Bootstrap par blocs de 20 mois (1 000 réplications) démontrant que les écarts inter-modèles ne sont pas statistiquement significatifs à 95% ; découverte que **46.2% des erreurs sont à moins de 1.0 °C d'une borne de discrétisation** (artefact du découpage en 3 classes).

## Étape 3 — Apprentissage non supervisé

`src/clustering.py` · `src/etape3_tuning.py` · `src/etape3_phase2.py` · `src/etape3_phase3.py` · `src/etape3_phase4.py` · `src/style.py` · `notebooks/03_clustering.ipynb`

**Instance** : un couple `(latitude, longitude, year)` sur les 11 années complètes **2015–2025** (`5 351` points × `11` ans = `58 861` lignes ; `2026` exclue car arrêtée en septembre). `latitude`, `longitude` et `year` n'entrent jamais dans le clustering.

**Jeux de variables** :
- **Jeu A** (24 variables) : profils mensuels `t2m_01..12`, `str_01..12` ;
- **Jeu A+B+C** (36 variables) : A + amplitudes intra-annuelles (B) + anomalies/pentes cumulées par rapport à 2015–2019 (C).

**Protocole (Phases 1 à 5)** :
1. **Phase 1 — Réglage (2015 fraîche & 2021 chaude, hors bug ECMWF)** : K-Means (`k=4`, `k-means++`, `n_init=10`), AGNES (`ward`, `k=4`, seul linkage non dégénéré), DBSCAN (`min_samples=40`, `eps` par **DBCV** + contraintes de validité, sans utiliser Silhouette), AutoEncoder-KMeans PyTorch (`(32,)`, goulot `10`, 5 graines, courbes train/val).
2. **Phase 2 — Comparaison avec et sans ACP** (`sans ACP`, `90 %`, `95 %`, `99 %`) : goulot AE toujours `< dim_entree` ; toutes les métriques (Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn, DBCV, inertie, stabilité graines/sous-échantillons 80 %, cohérence spatiale 8 voisins) calculées dans l'espace commun standardisé à 36 variables.
3. **Phase 3 — Choix argumenté** : règle écrite a priori (`reports/tables/03_03_regle_decision.md`), filtres d'éligibilité, rang moyen sur 8 métriques et test de robustesse *Leave-One-Metric-Out*.
4. **Phase 4 — Évolution 2015–2025** : comparaison **A seul vs A+B+C** et **Vue 1 (appariement hongrois annuel) vs Vue 2 (référence fixe 2015–2019)**, matrices de transition, cartes et tendances Theil-Sen / Mann-Kendall.
5. **Phase 5 — Charte graphique unique** (`src/style.py`, 300 dpi, virgule décimale, `data/dz.json`).

**Commandes Étape 3 dans l'ordre** :

```bash
python scripts/run_etape3_complet.py
jupyter nbconvert --to notebook --execute --inplace notebooks/03_clustering.ipynb
python scripts/verify_etape3.py
```

*(Durée mesurée du pipeline complet avec réglage PyTorch 5 graines : ~30 min ; Phase 2–5 seules : ~6 min).*

Index complet des figures et tableaux du rapport : [`reports/INDEX.md`](reports/INDEX.md).

## Docker

L'image sert JupyterLab sur le port lu dans `PORT` (8888 par défaut) et embarque
le jeu de substitution déjà prétraité :

```bash
docker build -t era5-dm .
docker run -e PORT=8888 -p 127.0.0.1:8888:8888 era5-dm
```

JupyterLab y est démarré **sans jeton** : à n'exposer que sur `127.0.0.1`.
