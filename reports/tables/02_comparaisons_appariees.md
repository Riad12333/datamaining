| modele_A      | modele_B      |   diff_f1_moyen |   ic95_bas |   ic95_haut |   se_diff | significatif_p05   | conclusion                                  |
|:--------------|:--------------|----------------:|-----------:|------------:|----------:|:-------------------|:--------------------------------------------|
| kNN           | SVM           |          0.0126 |    -0.0117 |      0.0402 |    0.0136 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| kNN           | Random Forest |          0.0022 |    -0.017  |      0.0207 |    0.0098 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| kNN           | AdaBoost      |          0.0181 |    -0.0045 |      0.0428 |    0.0124 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| kNN           | Vote Hard     |          0.0027 |    -0.0103 |      0.0163 |    0.0069 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| kNN           | Vote Soft     |          0.0049 |    -0.0123 |      0.0231 |    0.0094 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| SVM           | Random Forest |         -0.0101 |    -0.0312 |      0.0167 |    0.0119 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| SVM           | AdaBoost      |          0.0064 |    -0.0047 |      0.0215 |    0.0071 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| SVM           | Vote Hard     |         -0.0097 |    -0.0278 |      0.0074 |    0.0088 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| SVM           | Vote Soft     |         -0.007  |    -0.0166 |      0.002  |    0.005  | False              | Écart INFÉRIEUR à l'incertitude statistique |
| Random Forest | AdaBoost      |          0.0166 |    -0.0103 |      0.0378 |    0.0126 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| Random Forest | Vote Hard     |          0.001  |    -0.0095 |      0.0115 |    0.0053 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| Random Forest | Vote Soft     |          0.0033 |    -0.0154 |      0.0168 |    0.0082 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| AdaBoost      | Vote Hard     |         -0.0162 |    -0.0356 |      0.0032 |    0.0105 | False              | Écart INFÉRIEUR à l'incertitude statistique |
| AdaBoost      | Vote Soft     |         -0.0134 |    -0.0286 |     -0      |    0.01   | True               | Différence statistiquement significative    |
| Vote Hard     | Vote Soft     |          0.0022 |    -0.0072 |      0.0107 |    0.0046 | False              | Écart INFÉRIEUR à l'incertitude statistique |