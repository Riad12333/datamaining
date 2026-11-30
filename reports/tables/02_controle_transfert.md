| modele   |   taille_entrainement | hyperparametre                |   f1_macro |   accuracy | statut_transfert   |
|:---------|----------------------:|:------------------------------|-----------:|-----------:|:-------------------|
| kNN      |                 96318 | k=51, weights=uniform, p=1.0  |     0.8565 |     0.8678 | Optimal stable     |
| kNN      |                 96318 | k=101, weights=uniform, p=1.0 |     0.8636 |     0.8754 | Sous-optimal       |
| kNN      |                 96318 | k=201, weights=uniform, p=1.0 |     0.8684 |     0.8814 | Sous-optimal       |
| SVM RBF  |                 96318 | C=0.2, gamma=0.5*scale        |     0.8436 |     0.8643 | Stable dans SE     |
| SVM RBF  |                 96318 | C=0.5, gamma=0.5*scale        |     0.8413 |     0.8617 | Optimal stable     |
| SVM RBF  |                 96318 | C=1.0, gamma=0.5*scale        |     0.8361 |     0.8556 | Stable dans SE     |