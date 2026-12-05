# Détection d'anomalies sur signaux ECG par autoencodeur

Mini-projet du module **Machine Learning** (Master Ingénierie Informatique, Université Mohammed Premier, Oujda), réalisé en binôme avec Imane Batri.

## Objectif
Détecter les battements cardiaques anormaux avec une approche **non supervisée** : un autoencodeur entraîné uniquement sur des signaux normaux reconstruit mal ce qu'il n'a jamais vu.

## Principe
1. Un encodeur compresse chaque signal ECG (140 points) en 8 valeurs, puis un décodeur symétrique le reconstruit.
2. Le modèle est entraîné **uniquement sur les battements normaux** (classe 1 du dataset).
3. Pour un nouveau signal, on calcule l'**erreur de reconstruction** (MAE).
4. Si l'erreur dépasse un **seuil** (moyenne + 2 écarts-types des erreurs normales), le signal est signalé comme anomalie.

## Données
Dataset **ECG5000** : 5 000 battements, 140 points chacun. Classe 1 = normal, classes 2 à 5 = anomalies. Le fichier est fourni dans `data/ecg_final.txt`.
Découpage 80 % / 20 % (`random_state=111`), puis normalisation MinMax : 2 356 signaux normaux et 1 644 anomalies à l'entraînement, 563 normaux et 437 anomalies au test.

## Modèle
Encodeur : Dense 64 → 32 → 16 → 8 (ReLU). Décodeur : 16 → 32 → 64 → 140 (ReLU puis sigmoïde).
Optimiseur Adam, perte MAE, arrêt anticipé (patience 10, 200 époques maximum), taille de lot 32.

## Résultats (jeu de test)

| Mesure | Valeur |
|---|---|
| Seuil d'anomalie | 0,0354 |
| Erreur moyenne, signaux normaux | 0,0186 |
| Erreur moyenne, anomalies | 0,0738 |
| Signaux normaux bien classés | 540 / 563 (95,9 %) |
| Anomalies détectées | 435 / 437 (99,5 %) |

![Résultats de l'autoencodeur](results/resultats_autoencodeur.png)

## Lancer le projet
```bash
git clone https://github.com/soukainaelgarni/ecg-anomalies-autoencodeur.git
cd ecg-anomalies-autoencodeur
pip install -r requirements.txt
jupyter notebook notebooks/autoencodeur_ecg5000.ipynb
```
Exécute les cellules dans l'ordre. Le chemin du fichier de données est relatif (`../data/ecg_final.txt`).

## Limites
- Le seuil est calculé à partir des erreurs des signaux normaux du **jeu de test** : l'évaluation est donc un peu optimiste. Il serait plus rigoureux de le fixer sur un jeu de validation séparé.
- La validation pendant l'entraînement inclut des anomalies, et la perte de validation reste au-dessus de la perte d'entraînement.
- Précision, rappel et F1 ne sont pas calculés ; seuls les taux de bonne classification sont affichés.
- Les données sont un jeu public de référence : aucun cas d'usage clinique réel n'a été testé.

## Technologies
Python, TensorFlow/Keras, scikit-learn, Pandas, NumPy, Matplotlib, Jupyter.
