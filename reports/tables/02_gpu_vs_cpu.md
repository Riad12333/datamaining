# Diagnostic Matériel : GPU vs CPU

| Composant | Statut | Détails |
|---|---|---|
| **GPU NVIDIA** | Disponible | NVIDIA GeForce RTX 4070 Ti SUPER (Pilote 582.67) |
| **Bibliothèque RAPIDS cuML** | Non disponible | Non disponible (environnement Windows sans RAPIDS) |
| **Mode d'exécution retenu** | **CPU Multithread** | Scikit-learn avec `n_jobs=-1` (16 cœurs physiques/logiques) |

> **Note méthodologique :** Conformément à la directive prof, en l'absence de `cuML` natif sous Windows, l'ensemble des modèles est exécuté de manière homogène sur CPU avec `n_jobs=-1`. Aucun modèle n'est mélangé entre GPU et CPU afin de garantir une stricte comparabilité des temps d'ajustement.
