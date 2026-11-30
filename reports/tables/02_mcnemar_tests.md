| modele_A      | modele_B      |   n_A_bon_B_faux |   n_B_bon_A_faux |   statistique_chi2 |    p_value | significatif_p05   | conclusion                             |
|:--------------|:--------------|-----------------:|-----------------:|-------------------:|-----------:|:-------------------|:---------------------------------------|
| kNN           | SVM           |             3922 |             2665 |             239.49 | 5.0746e-54 | True               | Désaccord statistiquement significatif |
| kNN           | Random Forest |             2909 |             2775 |               3.11 | 0.077714   | False              | Écart non discernable                  |
| kNN           | AdaBoost      |             4475 |             2799 |             385.71 | 7.1238e-86 | True               | Désaccord statistiquement significatif |
| kNN           | Vote Hard     |             1780 |             1581 |              11.66 | 0.00063708 | True               | Désaccord statistiquement significatif |
| kNN           | Vote Soft     |             2531 |             2159 |              29.35 | 6.0486e-08 | True               | Désaccord statistiquement significatif |
| SVM           | Random Forest |             2213 |             3336 |             226.87 | 2.8751e-51 | True               | Désaccord statistiquement significatif |
| SVM           | AdaBoost      |             2482 |             2063 |              38.44 | 5.6373e-10 | True               | Désaccord statistiquement significatif |
| SVM           | Vote Hard     |             1084 |             2142 |             346.33 | 2.6738e-77 | True               | Désaccord statistiquement significatif |
| SVM           | Vote Soft     |              570 |             1455 |             385.9  | 6.4499e-86 | True               | Désaccord statistiquement significatif |
| Random Forest | AdaBoost      |             4102 |             2560 |             356.45 | 1.6681e-79 | True               | Désaccord statistiquement significatif |
| Random Forest | Vote Hard     |             1194 |             1129 |               1.76 | 0.18422    | False              | Écart non discernable                  |
| Random Forest | Vote Soft     |             1938 |             1700 |              15.44 | 8.5188e-05 | True               | Désaccord statistiquement significatif |
| AdaBoost      | Vote Hard     |             1928 |             3405 |             408.51 | 7.7407e-91 | True               | Désaccord statistiquement significatif |
| AdaBoost      | Vote Soft     |             1718 |             3022 |             358.19 | 6.9862e-80 | True               | Désaccord statistiquement significatif |
| Vote Hard     | Vote Soft     |              808 |              635 |              20.5  | 5.9577e-06 | True               | Désaccord statistiquement significatif |