| ablation                                       |   n_features |   rf_f1_macro |   svm_f1_macro |
|:-----------------------------------------------|-------------:|--------------:|---------------:|
| Complet (14 features)                          |           14 |        0.8622 |         0.8757 |
| Sans 'year'                                    |           13 |        0.8604 |         0.8706 |
| Sans dérivées physiques ('wind_speed', 'rnet') |           12 |        0.864  |         0.8767 |
| Sans transformations log (tp/e bruts si dispo) |           12 |        0.8619 |         0.8702 |