| piste                                   | variante                         |   f1_macro_val |   gain_vs_baseline | superieur_1_se   | decision        |
|:----------------------------------------|:---------------------------------|---------------:|-------------------:|:-----------------|:----------------|
| Baseline (Random Forest standard)       | Non modifie                      |         0.8802 |             0      | False            | Reference       |
| Piste (a) - Ponderation temporelle      | Decay exp=0.05                   |         0.88   |            -0.0002 | False            | Rejete (< 1 SE) |
| Piste (a) - Ponderation temporelle      | Decay exp=0.1                    |         0.88   |            -0.0002 | False            | Rejete (< 1 SE) |
| Piste (a) - Ponderation temporelle      | Decay exp=0.2                    |         0.8804 |             0.0002 | False            | Rejete (< 1 SE) |
| Piste (b) - Formulation ordinale        | Frank & Hall (2 arbres binaires) |         0.8792 |            -0.001  | False            | Rejete (< 1 SE) |
| Piste (c) - Seuil decision classe froid | Seuil optimal=0.33               |         0.8802 |             0      | False            | Rejete (< 1 SE) |