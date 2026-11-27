# Fiche de décisions — Projet 2 INF1007

**Statut :** propositions de travail à présenter à l'auxiliaire. Les validations
ne sont pas déclarées comme obtenues.

| Choix | Options envisagées | Choix retenu et justification | Validation |
| --- | --- | --- | --- |
| Domaine | Voitures, sport, environnement | Voitures d'occasion : l'application répond à une question concrète, le prix probable. | A — à présenter |
| Jeu de données | `car data.csv` (301 lignes), `Car details v3.csv` (8 128 lignes), `car details v4.csv` (2 059 lignes) dans la même archive | Fichier `CAR DETAILS FROM CAR DEKHO.csv` de Kaggle, version 4; 4 340 lignes et 8 colonnes, avec variables numériques et catégorielles. `car data.csv` échoue au minimum de 500 lignes; les deux autres ont davantage de valeurs manquantes. Licence affichée : ODbL 1.0. | B — à présenter |
| Cible et métrique | Prix (`selling_price`); RMSE, MAE, R² | Convertir le prix d'origine en CAD au taux fixe indicatif de 1 INR = 0,01529 CAD (Banque du Canada, 2026-11-17); RMSE comme métrique principale car elle est exprimée en CAD; comparer aussi le R² et la RMSE d'une prédiction de moyenne. | C — à présenter avant l'entraînement |
| Caractéristiques | Garder ou enlever `name` | Utiliser `year`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`. Enlever `name` du modèle, car 1 491 valeurs rendent le champ de l'interface difficile à utiliser. | À confirmer avec C |
| Modèle | Régression linéaire, arbre, forêt aléatoire | Régression linéaire calculée avec `numpy.linalg.lstsq`; catégories converties avec `pandas.get_dummies`; comparaison à la prédiction moyenne. Le modèle garde le code dépendant des quatre bibliothèques demandées. | C — à présenter avant l'entraînement |
| Interface | Widgets Matplotlib, Tkinter, PyQt/PySide, Streamlit | Widgets Matplotlib pour éviter une bibliothèque d'interface additionnelle tout en gardant une fenêtre graphique locale. | D — à présenter avant le code de l'interface |
| Maquette | Fenêtre avec champs, estimation, graphique, historique | Champs numériques et choix radio à gauche; résultat et bouton historique dessous; distribution des prix à droite. Dessiner cette proposition sur papier et la faire approuver avant la démonstration. | D — dessin et approbation à faire |
| Nettoyage | Garder ou retirer les doublons et valeurs extrêmes | Retirer les lignes invalides et les doublons exacts; conserver les valeurs extrêmes plausibles et discuter de leur effet. | À documenter après validation |

## Maquette proposée à recopier sur papier

```text
+--------------------------------------------------------------+
| Estimation du prix d'une voiture d'occasion                  |
| Exercice pédagogique — prix en CAD                           |
| Année [____]             Distribution des prix               |
| Kilomètres [____]        [histogramme + estimation]          |
| Carburant [liste]                                            |
| Vendeur [liste]                                               |
| Transmission [liste]                                          |
| Propriétaires [liste]                                         |
| [Prédire] [Voir l'historique]                                 |
| Prix estimé : CAD ...                                         |
+--------------------------------------------------------------+
```

Cette maquette numérique aide à préparer le dessin; elle ne remplace pas le
dessin papier demandé par l'énoncé.
