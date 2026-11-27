# Projet 2 INF1007 — Estimer le prix d'une voiture

Cette application estime le prix de vente d'une voiture d'occasion à partir de son
année, de son kilométrage, de son carburant, de son vendeur, de sa transmission et
de ses propriétaires précédents. Le prix est exprimé en dollars canadiens (CAD).
L'estimation est un exercice pédagogique, pas une évaluation professionnelle.

Les données d'origine donnent les prix en roupies indiennes (INR). Le programme
les convertit au taux fixe indicatif de **1 INR = 0,01529 CAD**, taux quotidien
de la Banque du Canada du **17 novembre 2026** (série
[FXINRCAD](https://www.bankofcanada.ca/valet/observations/FXINRCAD/json)).
Ce taux n'est pas actualisé automatiquement; les résultats restent des
estimations pédagogiques.

## Données

Le projet utilise le fichier `CAR DETAILS FROM CAR DEKHO.csv` du jeu
[Vehicle Dataset from CarDekho sur Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho),
version 4. La page Kaggle indique la licence
[Open Data Commons Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Le fichier est conservé dans `data/voitures.csv` avec son attribution à Nehal Birla
et un lien vers la licence.

Le CSV original vérifié contient 4 340 lignes et 8 colonnes. Il respecte donc la
limite de 500 à 50 000 observations et contient plus de 5 caractéristiques. Le
nettoyage vérifié a gardé 3 577 lignes, retiré 763 doublons exacts et aucune
ligne invalide.

Trois autres fichiers CSV de la même archive ont aussi été comparés : `car
data.csv` ne contient que 301 lignes et échoue au minimum de 500; `Car details
v3.csv` en contient 8 128 mais a des valeurs manquantes; `car details v4.csv`
en contient 2 059 et a aussi des valeurs manquantes. Le fichier retenu respecte
la taille demandée et a moins de nettoyage à expliquer.

La colonne `name` n'est pas utilisée comme entrée : elle contient 1 491 noms
différents dans ce fichier et donnerait une liste de choix trop longue. Le modèle
utilise les six autres caractéristiques :

| Type | Caractéristiques |
| --- | --- |
| Numériques | `year`, `km_driven` |
| Catégorielles | `fuel`, `seller_type`, `transmission`, `owner` |
| Cible | `selling_price` |

Le CSV vérifié ne comporte aucune valeur manquante. Le programme compte aussi
les valeurs aberrantes selon la règle habituelle de l'écart interquartile
(hors de `Q1 - 1,5 × IQR` et `Q3 + 1,5 × IQR`). Après nettoyage, il en a trouvé
37 pour l'année, 106 pour le kilométrage et 170 pour le prix. Il les conserve :
une voiture très ancienne, chère ou très utilisée n'est pas automatiquement une
erreur. Les comptes sont enregistrés dans `models/metadonnees.json`.

## Modèle et évaluation

Le projet utilise une régression linéaire calculée avec `numpy.linalg.lstsq`.
Les catégories sont converties en colonnes indicatrices avec
`pandas.get_dummies`; les colonnes numériques sont normalisées à partir des
données d'entraînement. Les données sont séparées en 80 % pour l'entraînement
et 20 % pour le test, avec la graine `42`.

La cible est convertie en CAD avant l'entraînement. La métrique principale est
la RMSE : elle mesure l'erreur dans la même unité que le prix (CAD) et pénalise
davantage les grandes erreurs. Le résultat est comparé à une référence simple
qui prédit toujours le prix moyen de l'ensemble d'entraînement. Lors du
réentraînement vérifié, la RMSE du modèle était de **CAD 5 920**, contre
**CAD 7 635** pour la référence, et le R² était **0,398**. Les mesures affichées
sont en CAD; le R² reste sans unité. Le modèle fait mieux que la moyenne sur ce
test, mais l'erreur reste importante et ne rend pas les prix exacts. Les
résultats détaillés et le taux utilisé sont enregistrés dans
`models/metadonnees.json` et doivent être discutés avec leurs limites à la
présentation. Comme une régression linéaire peut calculer un prix négatif,
le programme ramène toute prédiction sous zéro à **0 CAD**. Cette limite
garantit un résultat non négatif, mais ne rend pas une estimation égale à zéro
précise ou réaliste.

## Installation et utilisation

Dans un terminal ouvert dans le dossier du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

L'application utilise quatre bibliothèques : pandas, Matplotlib, NumPy et
Seaborn. Pour exécuter les tests, installer aussi les outils de développement :

```powershell
python -m pip install -r requirements-dev.txt
```

Entraîner le modèle et enregistrer les résultats :

```powershell
python entrainer.py
```

Ouvrir ensuite l'application graphique dans Matplotlib :

```powershell
python main.py
```

Si le modèle sauvegardé n'existe pas, `main.py` l'entraîne automatiquement. Les
champs numériques et les choix radio permettent de saisir les caractéristiques.
Une prédiction valide est ajoutée à `data/historique_predictions.csv`; le bouton
**Historique** affiche les dernières prédictions. Le graphique intégré montre
la distribution des prix et la position de la nouvelle estimation.

L'entraînement crée `figures/exploration.png`, le modèle NumPy
`models/modele_voitures.npz` et les métadonnées JSON. L'application charge les
paramètres sauvegardés et ne réentraîne pas le modèle à chaque ouverture.

## Tests et couverture

Exécuter les tests et mesurer la couverture :

```powershell
coverage run --source=donnees,exceptions,modele,monnaie,interface -m pytest
coverage report -m
```

Le workflow GitHub Actions dans `.github/workflows/tests.yml` exécute aussi les
tests à chaque envoi ou demande de fusion. Les tests de logique et d'interface
ont réussi (**19 tests**); la couverture mesurée des modules testables est de
**91 %**. Le test d'interface vérifie la prédiction en CAD et l'ajout à
l'historique. La fenêtre Matplotlib doit encore être vérifiée visuellement; une
démonstration réelle reste à préparer.

## Organisation des fichiers

```text
Projet_2/
├── data/                 # CSV et historique local des prédictions
├── figures/              # Graphique d'exploration
├── models/               # Modèle NumPy et métadonnées JSON
├── tests/                # Tests de la logique et de l'interface
├── donnees.py            # Chargement, nettoyage et validation
├── exceptions.py         # Exception de validation
├── interface.py          # Fenêtre Matplotlib et historique
├── modele.py             # Entraînement NumPy, métriques et sauvegarde
├── monnaie.py            # Conversion INR vers CAD
├── main.py               # Point d'entrée graphique
├── entrainer.py          # Entraînement du modèle
├── DECISIONS.md          # Choix à présenter à l'auxiliaire
├── JOURNAL_IA.md         # Journal honnête d'utilisation de l'IA
├── requirements.txt      # Bibliothèques de l'application
└── requirements-dev.txt  # Outils de test
```

## Conception du code

`JeuDeDonnees` charge et nettoie le CSV; `ModeleVoitures` entraîne et charge le
modèle NumPy; `Application` assemble le modèle, les champs et le graphique.
`Variable` définit la validation commune, puis
`VariableNumerique` et `VariableCategorielle` la réalisent différemment. La RMSE
est calculée sans boucle avec NumPy.

Le tri des choix de catégories utilise une petite fonction `lambda` pour
classer les noms sans tenir compte des majuscules (outil du chapitre 7).

## Documentation consultée

- [pandas — `read_csv`](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)
- [pandas — `get_dummies`](https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html)
- [NumPy — `lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
- [Matplotlib — widgets](https://matplotlib.org/stable/gallery/widgets/index.html)
- [Seaborn — `histplot`](https://seaborn.pydata.org/generated/seaborn.histplot.html)
- [pytest — documentation](https://docs.pytest.org/en/stable/)
- [GitHub Actions — documentation](https://docs.github.com/actions)

## Étapes à terminer avec l'équipe

- Présenter le domaine et le CSV à l'auxiliaire (validations A et B).
- Faire approuver la cible, la métrique et le modèle avant l'entraînement
  (validation C), puis la technologie et la maquette papier avant l'interface
  (validation D). Les choix du dossier sont des propositions, pas des
  approbations inventées.
- Créer et partager le dépôt GitHub public, faire inviter le coéquipier, puis
  faire des commits réguliers des deux membres.
- Compléter la couverture mesurée, préparer la démonstration et répéter la
  présentation de 10 minutes.
