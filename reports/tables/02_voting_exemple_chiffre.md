=== EXEMPLE CHIFFRÉ PAS À PAS : DÉCISION D'UNE INSTANCE PAR VOTE ===
Classe réelle observée : CHAUD

1. Prédictions individuelles des 3 modèles de base :
   - kNN           : prédit 'chaud' avec P={'chaud': np.float64(1.0), 'froid': np.float64(0.0), 'tempere': np.float64(0.0)}
   - SVM (RBF)     : prédit 'chaud' avec P={'chaud': np.float64(0.997), 'froid': np.float64(0.0), 'tempere': np.float64(0.003)}
   - Random Forest : prédit 'chaud' avec P={'chaud': np.float64(0.993), 'froid': np.float64(0.0), 'tempere': np.float64(0.007)}

2. Déroulement du HARD VOTING (Majorité simple) :
   - Bulletins de vote : [kNN: 'chaud', SVM: 'chaud', RF: 'chaud']
   - Décompte : {'chaud': 3, 'froid': 0, 'tempere': 0}
   -> DÉCISION HARD VOTING = 'chaud' (Succès: True)

3. Déroulement du SOFT VOTING (Moyenne des probabilités) :
   - Poids appliqués : kNN=1.0, SVM=1.0, RF=1.0
   - Probabilités combinées :
     * P(chaud  ) = (1.0*1.0 + 1.0*0.9972 + 1.0*0.9931) / 3.0 = 0.9968
     * P(froid  ) = (1.0*0.0 + 1.0*0.0 + 1.0*0.0) / 3.0 = 0.0000
     * P(tempere) = (1.0*0.0 + 1.0*0.0028 + 1.0*0.0069) / 3.0 = 0.0032
   -> DÉCISION SOFT VOTING = 'chaud' (Succès: True)
