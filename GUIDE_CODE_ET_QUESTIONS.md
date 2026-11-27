# Guide de code complet — projet CarDekho

Tu voulais d’abord comprendre la structure, puis voir le code et savoir à quoi sert chaque partie. Ce guide suit cet ordre et cite le code actuel du projet, sans recopier les fichiers de données ni ajouter de code de présentation.

## 1. La structure, en partant de zéro

Le projet a trois étapes : **préparer des données → apprendre une formule → l’utiliser dans une fenêtre**.

```text
Projet_2/
├── data/       voitures.csv et historique_predictions.csv
├── models/     modele_voitures.npz et metadonnees.json
├── figures/    exploration.png
├── tests/      tests automatiques
├── donnees.py  lecture, nettoyage, validation
├── modele.py   entraînement, mesures, sauvegarde, prédiction
├── interface.py formulaire, résultat, graphique, historique
├── monnaie.py  conversion INR vers CAD
├── exceptions.py erreur personnalisée
├── main.py    relie les modules et lance l’application
└── entrainer.py réentraîne le modèle
```

Les modules Python sont à la racine, pas dans `src/`. `requirements.txt` liste pandas, Matplotlib, NumPy et Seaborn; `requirements-dev.txt` ajoute pytest et coverage.

### L’ordre réel à l’exécution

1. `main.py` crée le chargeur de données et le modèle.
2. `modele.py` charge les fichiers sauvegardés; s’ils manquent, `main.py` lance `entrainer()`.
3. `interface.py` construit le formulaire depuis les métadonnées du modèle.
4. Au clic, les saisies passent par les validateurs de `donnees.py`.
5. Le modèle renvoie un prix CAD; l’interface l’affiche, actualise le graphique et enregistre la prédiction.

## 2. Les nombres à savoir expliquer

- 4 340 lignes originales; 3 577 après nettoyage; 763 doublons enlevés.
- Six caractéristiques : année, kilomètres, carburant, vendeur, transmission et propriétaire. `name` est exclue car elle aurait 1 491 choix.
- Séparation : 80 % entraînement, 20 % test; graine 42.
- RMSE modèle : CAD 5 920; référence de la moyenne : CAD 7 635; R² : 0,398.
- Le modèle bat la référence, mais une RMSE d’environ 6 000 CAD reste importante. Ce n’est pas une estimation professionnelle.
- La régression peut calculer un prix négatif; `predire` ramène alors le résultat à 0 CAD. Ce plancher évite les montants négatifs, mais ne rend pas une estimation de zéro réaliste.

## 3. Fichiers et code complet

Chaque résumé explique le rôle des fonctions; le bloc qui suit est le contenu
complet et commenté du fichier correspondant. Les commentaires expliquent les
étapes de traitement, les validations, les calculs et les décisions importantes;
ils évitent de répéter la signification de la ponctuation ou des syntaxes
standard, pour rester utiles quand tu présentes le code.


### [exceptions.py](./exceptions.py)

Définit DonneeInvalideError, notre erreur dédiée aux données et saisies invalides. Elle hérite de ValueError pour être interceptée séparément des erreurs de fichier.

```python
"""Exceptions utilisées par l'application."""


class DonneeInvalideError(ValueError):
    """Erreur levée lorsqu'une donnée ne respecte pas les critères attendus."""
```


### [monnaie.py](./monnaie.py)

Définit le taux fixe, sa date et sa source. convertir_inr_vers_cad multiplie un prix INR par le taux pour retourner un prix CAD.

```python
"""Conversion indicative des prix de roupies indiennes en dollars canadiens."""


# Taux fixe pour des résultats reproductibles hors ligne.
TAUX_CAD_PAR_INR = 0.01529
DATE_TAUX = "2026-11-17"
SOURCE_TAUX = "Banque du Canada, série FXINRCAD"


def convertir_inr_vers_cad(prix_inr: float) -> float:
    """Convertit un prix INR au taux fixe indiqué dans le projet."""
    # Multiplier par le taux convertit directement le montant en CAD.
    return float(prix_inr) * TAUX_CAD_PAR_INR
```


### [donnees.py](./donnees.py)

Les constantes distinguent colonnes requises, entrées et cible. `Variable` garde
le nom et l’étiquette; `VariableNumerique.valider` contrôle type et limites;
`VariableCategorielle.valider` vérifie l’appartenance à la liste. `JeuDeDonnees`
charge et nettoie le CSV. `creer_variables` construit les validateurs depuis les
métadonnées; `valider_saisies` les applique à tous les champs.

```python
"""Chargement, nettoyage et validation des données de voitures."""

import numpy as np
import pandas as pd

from exceptions import DonneeInvalideError


# Colonnes exigées dans le CSV; "name" est vérifiée, mais pas utilisée par le modèle.
COLONNES_REQUISES = [
    "name",
    "year",
    "selling_price",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
]
VARIABLES_NUMERIQUES = ["year", "km_driven"]
VARIABLES_CATEGORIELLES = ["fuel", "seller_type", "transmission", "owner"]
# "name" reste dans le CSV, mais n'est pas une entrée du formulaire.
VARIABLES_ENTREE = VARIABLES_NUMERIQUES + VARIABLES_CATEGORIELLES
CIBLE = "selling_price"


class Variable:
    """Classe de base pour une variable saisie dans l'application."""

    def __init__(self, nom: str, etiquette: str) -> None:
        # Le nom sert au code; l'étiquette sert à afficher un texte compréhensible.
        self._nom = nom
        self._etiquette = etiquette

    @property
    def nom(self) -> str:
        # Ces propriétés exposent les valeurs sans permettre de les remplacer.
        return self._nom

    @property
    def etiquette(self) -> str:
        return self._etiquette

    def valider(self, valeur: object) -> object:
        # Une sous-classe doit préciser sa propre règle de validation.
        raise NotImplementedError

    def __str__(self) -> str:
        # Afficher une variable donne son étiquette plutôt que son adresse mémoire.
        return self._etiquette


class VariableNumerique(Variable):
    """Valide une valeur numérique à l'intérieur d'un intervalle."""

    def __init__(
        self,
        nom: str,
        etiquette: str,
        minimum: float,
        maximum: float,
        entier: bool = False,
    ) -> None:
        # Initialise les attributs communs puis garde les règles numériques.
        super().__init__(nom, etiquette)
        self._minimum = minimum
        self._maximum = maximum
        self._entier = entier

    def valider(self, valeur: object) -> int | float:
        # Un champ vide est refusé avant toute conversion.
        if valeur is None or str(valeur).strip() == "":
            raise DonneeInvalideError(f"Le champ « {self.etiquette} » est obligatoire.")

        try:
            # Convertit le texte du champ en nombre pour comparer et calculer.
            nombre = float(valeur)
        except (TypeError, ValueError) as erreur:
            # Remplace l'erreur technique par un message destiné à l'utilisateur.
            raise DonneeInvalideError(
                f"« {self.etiquette} » doit être un nombre."
            ) from erreur

        # float() accepte NaN et infini; np.isfinite les refuse.
        if not np.isfinite(nombre):
            raise DonneeInvalideError(f"« {self.etiquette} » doit être un nombre valide.")
        # Certaines caractéristiques, comme l'année, ne peuvent pas être décimales.
        if self._entier and not nombre.is_integer():
            raise DonneeInvalideError(f"« {self.etiquette} » doit être un nombre entier.")
        # Les limites proviennent des données utilisées pour entraîner le modèle.
        if nombre < self._minimum or nombre > self._maximum:
            raise DonneeInvalideError(
                f"« {self.etiquette} » doit être entre "
                f"{self._minimum:g} et {self._maximum:g}."
            )

        # Retourne un vrai entier si demandé; sinon conserve le nombre décimal.
        if self._entier:
            return int(nombre)
        return nombre


class VariableCategorielle(Variable):
    """Valide une valeur choisie dans une liste de catégories."""

    def __init__(self, nom: str, etiquette: str, valeurs: list[str]) -> None:
        super().__init__(nom, etiquette)
        # Le tuple évite de modifier accidentellement les choix autorisés.
        self._valeurs = tuple(valeurs)

    @property
    def valeurs(self) -> tuple[str, ...]:
        return self._valeurs

    def valider(self, valeur: object) -> str:
        # Normalise les espaces avant de comparer au choix permis.
        texte = "" if valeur is None else str(valeur).strip()
        if texte not in self._valeurs:
            raise DonneeInvalideError(
                f"Choisis une valeur valide pour « {self.etiquette} »."
            )
        return texte


class JeuDeDonnees:
    """Charge et prépare le fichier CSV du projet."""

    def __init__(self, chemin: str) -> None:
        # Garde le chemin pour que le même objet puisse charger le CSV plus tard.
        self._chemin = chemin

    def charger(self) -> pd.DataFrame:
        try:
            # utf-8-sig accepte aussi les CSV qui commencent par une marque BOM.
            return pd.read_csv(self._chemin, encoding="utf-8-sig")
        except FileNotFoundError as erreur:
            # Le message ajoute le chemin utile au diagnostic.
            raise FileNotFoundError(
                f"Le fichier de données est introuvable : {self._chemin}"
            ) from erreur

    def nettoyer(self, donnees: pd.DataFrame) -> pd.DataFrame:
        # Vérifie la structure avant d'accéder aux colonnes attendues.
        colonnes_absentes = [
            nom for nom in COLONNES_REQUISES if nom not in donnees.columns
        ]
        if colonnes_absentes:
            liste = ", ".join(colonnes_absentes)
            raise DonneeInvalideError(f"Colonnes manquantes dans le CSV : {liste}.")

        # Travaille sur une copie pour ne pas modifier le DataFrame reçu.
        propres = donnees.copy()
        # Une valeur illisible devient NaN, puis est retirée par dropna.
        for nom in VARIABLES_NUMERIQUES + [CIBLE]:
            propres[nom] = pd.to_numeric(propres[nom], errors="coerce")

        # Une ligne n'est gardée que si toutes les entrées et la cible sont présentes.
        colonnes_utiles = VARIABLES_ENTREE + [CIBLE]
        propres = propres.dropna(subset=colonnes_utiles)
        # Les doublons exacts n'apportent pas d'observations indépendantes.
        propres = propres.drop_duplicates()
        # Écarte les valeurs impossibles : année/prix positifs, kilométrage non négatif.
        propres = propres[
            (propres["year"] > 0)
            & (propres["km_driven"] >= 0)
            & (propres[CIBLE] > 0)
        ]

        # Retire les espaces superflus qui empêcheraient de reconnaître les catégories.
        for nom in VARIABLES_CATEGORIELLES:
            propres[nom] = propres[nom].astype(str).str.strip()

        # Arrête le programme clairement si aucun exemple exploitable ne reste.
        if propres.empty:
            raise DonneeInvalideError(
                "Aucune ligne valide ne reste dans le jeu de données."
            )
        # Réattribue un index continu après les suppressions de lignes.
        return propres.reset_index(drop=True)


def creer_variables(metadonnees: dict) -> list[Variable]:
    """Construit les validateurs de saisie à partir des métadonnées."""
    # Chaque entrée des métadonnées indique le type et les règles de son champ.
    variables: list[Variable] = []
    for info in metadonnees["variables"]:
        if info["type"] == "numerique":
            # Crée un validateur numérique avec bornes et règle entier/décimal.
            variables.append(
                VariableNumerique(
                    info["nom"],
                    info["etiquette"],
                    info["minimum"],
                    info["maximum"],
                    info.get("entier", False),
                )
            )
        elif info["type"] == "categorielle":
            # Crée un validateur limité aux choix appris dans le jeu de données.
            variables.append(
                VariableCategorielle(
                    info["nom"],
                    info["etiquette"],
                    info["valeurs"],
                )
            )
        else:
            # Un type inconnu signale des métadonnées incohérentes.
            raise DonneeInvalideError(
                f"Type de variable inconnu : {info['type']}."
            )
    return variables


def valider_saisies(
    variables: list[Variable],
    saisies: dict[str, object],
) -> dict[str, object]:
    """Valide chaque champ et retourne les valeurs prêtes pour le modèle."""
    # Le résultat contient uniquement les valeurs validées, sous leur nom de colonne.
    resultat: dict[str, object] = {}
    for variable in variables:
        # Refuse les champs absents au lieu de prédire avec une valeur implicite.
        if variable.nom not in saisies:
            raise DonneeInvalideError(
                f"Le champ « {variable.etiquette} » est obligatoire."
            )
        # La classe concrète choisit la validation numérique ou catégorielle.
        resultat[variable.nom] = variable.valider(saisies[variable.nom])
    # Le dictionnaire peut maintenant être transmis au modèle.
    return resultat
```


### [modele.py](./modele.py)

`calculer_rmse_numpy` mesure l’erreur. Le constructeur de `ModeleVoitures` garde
les chemins et paramètres. `entrainer` nettoie, sépare les données, normalise,
ajuste les coefficients, évalue et sauvegarde. `_matrice` encode les catégories;
`_creer_metadonnees` prépare les champs et scores; `_creer_graphique` enregistre
les graphiques. `_sauvegarder` et `charger` persistent les paramètres;
`predire` réutilise les transformations du train; `__str__` décrit le modèle.

```python
"""Entraînement, évaluation et sauvegarde du modèle NumPy."""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from donnees import (
    CIBLE,
    VARIABLES_CATEGORIELLES,
    VARIABLES_ENTREE,
    VARIABLES_NUMERIQUES,
    JeuDeDonnees,
)
from exceptions import DonneeInvalideError
from monnaie import (
    DATE_TAUX,
    SOURCE_TAUX,
    TAUX_CAD_PAR_INR,
    convertir_inr_vers_cad,
)


ETIQUETTES = {
    "year": "Année du véhicule",
    "km_driven": "Kilomètres parcourus",
    "fuel": "Type de carburant",
    "seller_type": "Type de vendeur",
    "transmission": "Transmission",
    "owner": "Nombre de propriétaires",
}


def calculer_rmse_numpy(reel: np.ndarray, predit: np.ndarray) -> float:
    """Calcule l'erreur quadratique moyenne avec une opération NumPy."""
    # L'erreur de chaque voiture est son prix réel moins le prix estimé.
    erreurs = np.asarray(reel, dtype=float) - np.asarray(predit, dtype=float)
    # Carré, moyenne puis racine : le résultat reste dans l'unité du prix (CAD).
    return float(np.sqrt(np.mean(erreurs**2)))


class ModeleVoitures:
    """Entraîne, évalue, sauvegarde et utilise un modèle linéaire."""

    def __init__(
        self,
        jeu: JeuDeDonnees,
        chemin_modele: str,
        chemin_metadonnees: str,
        chemin_graphique: str,
    ) -> None:
        # Le chargeur et les chemins sont injectés pour réutiliser le modèle facilement.
        self._jeu = jeu
        self._chemin_modele = chemin_modele
        self._chemin_metadonnees = chemin_metadonnees
        self._chemin_graphique = chemin_graphique
        # Ces tableaux seront remplis à l'entraînement ou au chargement du modèle.
        self._colonnes: list[str] = []
        self._moyennes = np.array([])
        self._ecarts_types = np.array([])
        self._coefficients = np.array([])
        self._metadonnees: dict = {}

    def entrainer(self) -> dict[str, float]:
        """Entraîne la régression, la compare à la moyenne et sauvegarde."""
        # Charge le CSV original, puis applique le nettoyage commun au projet.
        brutes = self._jeu.charger()
        propres = self._jeu.nettoyer(brutes)
        # Le projet exige au moins 500 observations valides après nettoyage.
        if len(propres) < 500:
            raise DonneeInvalideError(
                "Le jeu nettoyé doit contenir au moins 500 observations."
            )

        # Convertit les entrées en colonnes numériques; la cible est convertie en CAD.
        matrice = self._matrice(propres, entrainement=True)
        prix = propres[CIBLE].to_numpy(dtype=float) * TAUX_CAD_PAR_INR
        # La graine rend la séparation entraînement/test reproductible.
        indices = np.random.default_rng(42).permutation(len(propres))
        limite = int(len(propres) * 0.8)
        indices_train, indices_test = indices[:limite], indices[limite:]
        # Les mêmes indices séparent caractéristiques et prix correspondants.
        x_train, x_test = matrice[indices_train], matrice[indices_test]
        y_train, y_test = prix[indices_train], prix[indices_test]

        # Calculer sur le train seulement évite une fuite du test.
        self._moyennes = x_train.mean(axis=0)
        self._ecarts_types = x_train.std(axis=0)
        # Une colonne constante aurait un écart-type nul.
        self._ecarts_types[self._ecarts_types == 0] = 1
        x_train_normalise = (x_train - self._moyennes) / self._ecarts_types
        x_test_normalise = (x_test - self._moyennes) / self._ecarts_types
        # La colonne de 1 ajoute l'interception de la régression.
        x_train_normalise = np.column_stack(
            (np.ones(len(x_train_normalise)), x_train_normalise)
        )
        x_test_normalise = np.column_stack(
            (np.ones(len(x_test_normalise)), x_test_normalise)
        )

        # Résout les moindres carrés sans bibliothèque de modèle externe.
        self._coefficients = np.linalg.lstsq(
            x_train_normalise, y_train, rcond=None
        )[0]
        # Le produit matriciel applique l'interception et les coefficients appris.
        # Applique aussi le plancher utilisé en production pour évaluer le même comportement.
        predictions = np.maximum(
            0.0,
            x_test_normalise @ self._coefficients,
        )
        # La référence prédit la moyenne du train pour chaque ligne du test.
        predictions_reference = np.full(len(y_test), y_train.mean())
        # R² compare l'erreur du modèle à la variation totale des prix du test.
        variation = np.sum((y_test - y_test.mean()) ** 2)
        r2 = (
            1 - np.sum((y_test - predictions) ** 2) / variation
            if variation > 0
            else 0.0
        )
        metriques = {
            # La RMSE du modèle et celle de la référence sont toutes deux en CAD.
            "rmse_modele": calculer_rmse_numpy(y_test, predictions),
            "rmse_reference": calculer_rmse_numpy(
                y_test, predictions_reference
            ),
            "r2_modele": float(r2),
        }

        # Produit les livrables d'exploration, les métadonnées et le modèle chargé ensuite.
        self._creer_graphique(propres)
        self._creer_metadonnees(brutes, propres, metriques)
        self._sauvegarder()
        return metriques

    def _matrice(
        self,
        donnees: pd.DataFrame,
        entrainement: bool = False,
    ) -> np.ndarray:
        """Convertit les colonnes catégorielles en indicateurs numériques."""
        # Ne conserve que les six variables utilisées pour prédire.
        variables = donnees[VARIABLES_ENTREE].copy()
        for nom in VARIABLES_CATEGORIELLES:
            variables[nom] = variables[nom].astype(str)
        # Les catégories deviennent des colonnes numériques pour la régression.
        indicateurs = pd.get_dummies(
            variables,
            columns=VARIABLES_CATEGORIELLES,
            dtype=float,
        )
        if entrainement:
            # Mémorise le schéma afin de le reproduire lors de chaque prédiction.
            self._colonnes = indicateurs.columns.tolist()
        else:
            # Conserve le même ordre de colonnes qu'à l'entraînement.
            indicateurs = indicateurs.reindex(
                columns=self._colonnes,
                fill_value=0,
            )
        return indicateurs.to_numpy(dtype=float)

    def _creer_metadonnees(
        self,
        brutes: pd.DataFrame,
        propres: pd.DataFrame,
        metriques: dict[str, float],
    ) -> None:
        """Prépare les choix et les limites des champs de l'interface."""
        # Les métadonnées servent ensuite à construire les champs et leurs validations.
        variables = []
        for nom in VARIABLES_NUMERIQUES:
            valeurs = propres[nom]
            # Les limites numériques sont celles observées dans les données nettoyées.
            variables.append(
                {
                    "nom": nom,
                    "etiquette": ETIQUETTES[nom],
                    "type": "numerique",
                    "minimum": int(valeurs.min()),
                    "maximum": int(valeurs.max()),
                    "entier": True,
                }
            )

        for nom in VARIABLES_CATEGORIELLES:
            # Trie les choix sans distinguer majuscules et minuscules.
            choix = sorted(
                propres[nom].unique().tolist(),
                key=lambda valeur: str(valeur).casefold(),
            )
            variables.append(
                {
                    "nom": nom,
                    "etiquette": ETIQUETTES[nom],
                    "type": "categorielle",
                    "valeurs": choix,
                }
            )

        valeurs_aberrantes = {}
        # On compte les valeurs extrêmes pour les décrire, sans les supprimer.
        for nom in VARIABLES_NUMERIQUES + [CIBLE]:
            premier_quartile = propres[nom].quantile(0.25)
            troisieme_quartile = propres[nom].quantile(0.75)
            ecart = troisieme_quartile - premier_quartile
            minimum = premier_quartile - 1.5 * ecart
            maximum = troisieme_quartile + 1.5 * ecart
            valeurs_aberrantes[nom] = int(
                ((propres[nom] < minimum) | (propres[nom] > maximum)).sum()
            )

        # Les métadonnées résument la provenance, la conversion, le nettoyage et l'évaluation.
        doublons_retires = int(len(brutes) - len(brutes.drop_duplicates()))
        self._metadonnees = {
            "source": "Vehicle Dataset from CarDekho, version 4, Kaggle",
            "fichier": "CAR DETAILS FROM CAR DEKHO.csv",
            "cible": CIBLE,
            "modele": "Régression linéaire avec NumPy",
            "monnaie": "CAD",
            "conversion_monnaie": {
                "de": "INR",
                "vers": "CAD",
                "taux_cad_par_inr": TAUX_CAD_PAR_INR,
                "date": DATE_TAUX,
                "source": SOURCE_TAUX,
                "url": "https://www.bankofcanada.ca/valet/observations/FXINRCAD/json",
            },
            "variables": variables,
            "prix_observes": [
                convertir_inr_vers_cad(prix)
                for prix in propres[CIBLE].astype(float)
            ],
            "donnees": {
                "lignes_avant_nettoyage": int(len(brutes)),
                "lignes_apres_nettoyage": int(len(propres)),
                "doublons_retires": doublons_retires,
                "lignes_invalides_retires": int(
                    len(brutes) - doublons_retires - len(propres)
                ),
                "valeurs_manquantes_avant_nettoyage": int(
                    brutes.isna().sum().sum()
                ),
                "valeurs_aberrantes_iqr_conservees": valeurs_aberrantes,
            },
            "evaluation": {
                "test_fraction": 0.2,
                "graine_aleatoire": 42,
                "metriques": metriques,
            },
        }

    def _creer_graphique(self, donnees: pd.DataFrame) -> None:
        """Enregistre deux graphiques d'exploration en CAD."""
        # Convertit les prix avant de tracer pour garder les axes en dollars canadiens.
        prix_cad = donnees[CIBLE] * TAUX_CAD_PAR_INR
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))

        # L'histogramme montre la fréquence des différents prix.
        sns.histplot(x=prix_cad, bins=30, color="#3572A5", ax=axes[0])
        axes[0].set_title("Distribution des prix")
        axes[0].set_xlabel("Prix de vente (CAD)")
        axes[0].set_ylabel("Nombre de voitures")

        # Le nuage de points compare l'année du véhicule à son prix.
        sns.scatterplot(
            x=donnees["year"],
            y=prix_cad,
            alpha=0.35,
            color="#2A9D8F",
            ax=axes[1],
        )
        axes[1].set_title("Prix selon l'année")
        axes[1].set_xlabel("Année")
        axes[1].set_ylabel("Prix de vente (CAD)")

        # Ajuste la mise en page, enregistre l'image, puis libère la mémoire graphique.
        figure.tight_layout()
        figure.savefig(self._chemin_graphique, dpi=150)
        plt.close(figure)

    def _sauvegarder(self) -> None:
        """Enregistre les paramètres numériques et les métadonnées."""
        # Le fichier NPZ contient les tableaux nécessaires pour refaire une prédiction.
        np.savez(
            self._chemin_modele,
            coefficients=self._coefficients,
            moyennes=self._moyennes,
            ecarts_types=self._ecarts_types,
            colonnes=np.asarray(self._colonnes, dtype=str),
        )
        # Le JSON conserve les informations descriptives et les choix de l'interface.
        pd.Series(self._metadonnees).to_json(
            self._chemin_metadonnees,
            force_ascii=False,
            indent=2,
        )

    def charger(self) -> dict:
        """Charge les paramètres enregistrés pour prédire sans réentraîner."""
        try:
            # Le fichier contient des tableaux numériques; aucun pickle requis.
            with np.load(self._chemin_modele, allow_pickle=False) as fichier:
                self._coefficients = fichier["coefficients"]
                self._moyennes = fichier["moyennes"]
                self._ecarts_types = fichier["ecarts_types"]
                self._colonnes = fichier["colonnes"].tolist()
        except FileNotFoundError as erreur:
            raise FileNotFoundError(
                "Modèle absent. Lance d'abord : python entrainer.py"
            ) from erreur

        self._metadonnees = pd.read_json(
            self._chemin_metadonnees,
            typ="series",
        ).to_dict()
        # Renvoie aussi les métadonnées à l'interface qui crée les champs de saisie.
        return self._metadonnees

    def predire(self, caracteristiques: dict[str, object]) -> float:
        """Retourne le prix CAD prédit pour une voiture validée."""
        # Évite un résultat trompeur si le modèle n'a pas encore été chargé.
        if self._coefficients.size == 0:
            raise RuntimeError("Charge ou entraîne le modèle avant de prédire.")

        # Pandas transforme le dictionnaire d'une voiture en une ligne tabulaire.
        ligne = pd.DataFrame([caracteristiques])
        matrice = self._matrice(ligne)
        # Réutilise exactement les moyennes et écarts-types calculés à l'entraînement.
        normalisee = (matrice - self._moyennes) / self._ecarts_types
        normalisee = np.column_stack((np.ones(len(normalisee)), normalisee))
        # Une régression linéaire peut être négative; un prix estimé ne descend pas sous zéro.
        prix = float((normalisee @ self._coefficients)[0])
        return max(0.0, prix)

    def __str__(self) -> str:
        return "Modèle de prédiction : régression linéaire NumPy"
```


### [interface.py](./interface.py)

`__init__` conserve le modèle et les métadonnées; `_construire_fenetre` place
les éléments. `_creer_champ_numerique` et `_creer_choix` fabriquent les entrées.
`_predire` lit et valide avant d’appeler le modèle. `_afficher_message` change
le résultat; `_dessiner_graphique` trace les prix et la prédiction.
`_ajouter_historique` écrit le CSV; `_afficher_historique` montre les 15 dernières
prédictions; `lancer` ouvre la fenêtre.

```python
"""Interface graphique locale construite avec les widgets Matplotlib."""

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.widgets import Button, RadioButtons, TextBox

from donnees import creer_variables, valider_saisies
from exceptions import DonneeInvalideError
from modele import ModeleVoitures


class Application:
    """Affiche les champs, les prédictions, le graphique et l'historique."""

    def __init__(
        self,
        modele: ModeleVoitures,
        metadonnees: dict,
        chemin_historique: str,
    ) -> None:
        # Conserve le modèle, ses métadonnées et le chemin du journal.
        self._modele = modele
        self._metadonnees = metadonnees
        self._chemin_historique = chemin_historique
        # Prépare les validateurs et les prix à afficher à partir des métadonnées.
        self._variables = creer_variables(metadonnees)
        self._prix = metadonnees["prix_observes"]
        # Ces dictionnaires relient chaque nom de colonne à son widget.
        self._champs_numeriques = {}
        self._choix = {}
        # Garder des références empêche Matplotlib de supprimer les widgets.
        self._widgets = []
        self._construire_fenetre()

    def _construire_fenetre(self) -> None:
        """Place les champs, les boutons et le graphique."""
        # Crée la fenêtre principale et son titre.
        self._figure = plt.figure(figsize=(14, 8))
        self._figure.suptitle(
            "Estimation du prix d'une voiture d'occasion",
            fontsize=16,
            fontweight="bold",
        )
        self._figure.text(
            0.03,
            0.93,
            "Prix en CAD. Taux fixe indicatif : 1 INR = 0,01529 CAD "
            "(Banque du Canada, 2026-11-17).",
            fontsize=10,
        )

        # Place les deux champs numériques à gauche.
        self._creer_champ_numerique("year", "Année", 0.03)
        self._creer_champ_numerique("km_driven", "Kilomètres", 0.27)
        # Les positions [gauche, bas, largeur, hauteur] rangent les choix radio.
        self._creer_choix("fuel", "Carburant", [0.03, 0.48, 0.20, 0.33])
        self._creer_choix("seller_type", "Vendeur", [0.27, 0.58, 0.20, 0.23])
        self._creer_choix(
            "transmission",
            "Transmission",
            [0.27, 0.42, 0.20, 0.14],
        )
        self._creer_choix("owner", "Propriétaires", [0.27, 0.15, 0.20, 0.23])

        # Réserve une grande zone au graphique et deux zones aux boutons.
        self._axes_prix = self._figure.add_axes([0.53, 0.16, 0.44, 0.70])
        self._axes_predire = self._figure.add_axes([0.03, 0.07, 0.15, 0.07])
        self._axes_historique = self._figure.add_axes([0.21, 0.07, 0.20, 0.07])
        self._bouton_predire = Button(self._axes_predire, "Prédire")
        self._bouton_historique = Button(self._axes_historique, "Historique")
        self._bouton_predire.on_clicked(self._predire)
        self._bouton_historique.on_clicked(self._afficher_historique)
        self._widgets.extend([self._bouton_predire, self._bouton_historique])

        self._resultat = self._figure.text(
            0.03,
            0.015,
            "Modifie les caractéristiques, puis clique sur « Prédire ».",
            fontsize=11,
        )
        self._dessiner_graphique()

    def _creer_champ_numerique(self, nom: str, etiquette: str, gauche: float) -> None:
        """Ajoute un champ de texte pour une valeur numérique."""
        # Retrouve les limites calculées à l'entraînement pour choisir une valeur initiale.
        info = next(
            variable for variable in self._metadonnees["variables"]
            if variable["nom"] == nom
        )
        initial = str((int(info["minimum"]) + int(info["maximum"])) // 2)
        # Ajoute le champ à la figure puis le garde accessible par son nom de colonne.
        axes = self._figure.add_axes([gauche, 0.83, 0.20, 0.06])
        # Placer le titre au-dessus évite le débordement à gauche.
        axes.set_title(etiquette, loc="left", fontsize=10, pad=2)
        champ = TextBox(axes, "", initial=initial)
        self._champs_numeriques[nom] = champ
        self._widgets.append(champ)

    def _creer_choix(
        self,
        nom: str,
        etiquette: str,
        position: list[float],
    ) -> None:
        """Ajoute des boutons radio pour choisir une catégorie."""
        # Le validateur fournit la liste exacte des choix permis.
        variable = next(
            variable for variable in self._variables
            if variable.nom == nom
        )
        axes = self._figure.add_axes(position)
        axes.set_title(etiquette, loc="left", fontsize=10, pad=2)
        choix = RadioButtons(axes, variable.valeurs, active=0, activecolor="#2A9D8F")
        for texte in choix.labels:
            texte.set_fontsize(9)
        # Mémorise le widget pour lire plus tard le choix de l'utilisateur.
        self._choix[nom] = choix
        self._widgets.append(choix)

    def _predire(self, evenement=None) -> None:
        """Valide les champs, affiche le prix et ajoute la prédiction."""
        # Lit le texte des champs numériques et la sélection de chaque groupe radio.
        saisies = {
            nom: champ.text
            for nom, champ in self._champs_numeriques.items()
        }
        saisies.update(
            {nom: choix.value_selected for nom, choix in self._choix.items()}
        )

        try:
            # Ne pas prédire ni écrire l'historique avant la validation complète.
            caracteristiques = valider_saisies(self._variables, saisies)
            prix = self._modele.predire(caracteristiques)
            self._ajouter_historique(caracteristiques, prix)
        except DonneeInvalideError as erreur:
            # Une saisie incorrecte est montrée sans interrompre la fenêtre.
            self._afficher_message(str(erreur), couleur="#B00020")
            return
        except OSError as erreur:
            # Les erreurs de lecture/écriture du journal sont affichées clairement.
            self._afficher_message(
                f"La prédiction n'a pas pu être enregistrée : {erreur}",
                couleur="#B00020",
            )
            return

        # Affiche le montant arrondi et actualise le graphique avec la prédiction.
        self._afficher_message(f"Prix estimé : CAD {prix:,.0f}", couleur="#1B5E20")
        self._dessiner_graphique(prix)

    def _afficher_message(self, message: str, couleur: str) -> None:
        # Met à jour le texte, sa couleur, puis redessine sans bloquer l'interface.
        self._resultat.set_text(message)
        self._resultat.set_color(couleur)
        self._figure.canvas.draw_idle()

    def _dessiner_graphique(self, prix_predit: float | None = None) -> None:
        """Affiche la distribution des prix et le repère de prédiction."""
        # Efface l'ancien tracé pour ne pas superposer plusieurs histogrammes.
        self._axes_prix.clear()
        sns.histplot(
            x=self._prix,
            bins=25,
            color="#3572A5",
            edgecolor="white",
            ax=self._axes_prix,
        )
        self._axes_prix.set_title("Distribution des prix observés")
        self._axes_prix.set_xlabel("Prix de vente (CAD)")
        self._axes_prix.set_ylabel("Nombre de voitures")
        if prix_predit is not None:
            # Une ligne verticale permet de situer l'estimation dans la distribution.
            self._axes_prix.axvline(
                prix_predit,
                color="#E76F51",
                linestyle="--",
                label=f"Estimation : CAD {prix_predit:,.0f}",
            )
            self._axes_prix.legend()
        self._figure.canvas.draw_idle()

    def _ajouter_historique(
        self,
        caracteristiques: dict[str, object],
        prix: float,
    ) -> None:
        """Ajoute une ligne au fichier CSV des prédictions."""
        try:
            # Recharge les anciennes lignes pour ajouter sans écraser l'historique.
            historique = pd.read_csv(self._chemin_historique)
        except FileNotFoundError:
            # Au premier enregistrement, le tableau commence vide.
            historique = pd.DataFrame()

        # Prépare une ligne avec l'heure, les caractéristiques et le prix estimé.
        nouvelle_ligne = pd.DataFrame(
            [
                {
                    # UTC évite que l'heure du journal dépende du fuseau local.
                    "date": pd.Timestamp.now(tz="UTC").isoformat(
                        timespec="seconds"
                    ),
                    **caracteristiques,
                    "prix_estime_CAD": round(prix, 2),
                }
            ]
        )
        # Concatène puis écrit toutes les lignes; index=False évite une colonne inutile.
        pd.concat([historique, nouvelle_ligne], ignore_index=True).to_csv(
            self._chemin_historique,
            index=False,
            encoding="utf-8",
        )

    def _afficher_historique(self, evenement=None) -> None:
        """Ouvre une figure avec les quinze dernières prédictions."""
        try:
            # Lit les prédictions déjà enregistrées.
            historique = pd.read_csv(self._chemin_historique)
        except FileNotFoundError:
            # Informe l'utilisateur plutôt que d'ouvrir un tableau vide.
            self._afficher_message(
                "Aucune prédiction n'a encore été enregistrée.",
                couleur="#333333",
            )
            return

        # Affiche seulement la date et le prix, les deux informations utiles ici.
        figure, axes = plt.subplots(figsize=(9, 5))
        axes.axis("off")
        # tail(15) garde les quinze entrées les plus récentes du CSV.
        lignes = historique.tail(15)
        axes.table(
            cellText=lignes[["date", "prix_estime_CAD"]].values,
            colLabels=["Date", "Prix estimé (CAD)"],
            cellLoc="left",
            loc="center",
        )
        axes.set_title("Historique des prédictions")
        figure.tight_layout()
        plt.show(block=False)

    def lancer(self) -> None:
        """Affiche l'interface et démarre la boucle graphique."""
        # Matplotlib prend ensuite en charge les clics et le rafraîchissement.
        plt.show()
```


### [main.py](./main.py)

creer_modele relie le CSV et les chemins des artefacts. main charge le modèle ou le réentraîne s’il manque, puis ouvre l’interface.

```python
"""Point d'entrée de l'application de prédiction."""

from donnees import JeuDeDonnees
from interface import Application
from modele import ModeleVoitures


def creer_modele() -> ModeleVoitures:
    """Construit le modèle avec les chemins utilisés dans le projet."""
    # Centralise les chemins pour que l'application et le script d'entraînement les partagent.
    return ModeleVoitures(
        JeuDeDonnees("data/voitures.csv"),
        "models/modele_voitures.npz",
        "models/metadonnees.json",
        "figures/exploration.png",
    )


def main() -> None:
    """Charge le modèle, l'entraîne s'il manque, puis ouvre l'interface."""
    # Crée l'objet qui sait charger les données, le modèle et les métadonnées.
    modele = creer_modele()
    try:
        # Si les fichiers existent, l'application démarre sans réentraînement.
        metadonnees = modele.charger()
    except FileNotFoundError:
        # Au premier lancement, entraîne le modèle et affiche ses mesures d'évaluation.
        print("Le modèle est absent; entraînement en cours...")
        metriques = modele.entrainer()
        print(f"RMSE du modèle : CAD {metriques['rmse_modele']:,.0f}")
        print(f"RMSE de la référence : CAD {metriques['rmse_reference']:,.0f}")
        print(f"R² du modèle : {metriques['r2_modele']:.3f}")
        # Recharge les fichiers tout juste créés pour initialiser l'application.
        metadonnees = modele.charger()

    # Passe le modèle et ses informations à l'interface, puis ouvre la fenêtre.
    Application(
        modele,
        metadonnees,
        "data/historique_predictions.csv",
    ).lancer()


if __name__ == "__main__":
    # Évite de lancer l'application si main.py est importé comme module.
    main()
```


### [entrainer.py](./entrainer.py)

Point d’entrée pour réentraîner volontairement le modèle et afficher les métriques.

```python
"""Entraîne et sauvegarde le modèle du projet."""

from main import creer_modele


def main() -> None:
    # Réutilise la même configuration que l'application principale.
    modele = creer_modele()
    # Lance l'entraînement complet et récupère les métriques calculées.
    metriques = modele.entrainer()
    print("Modèle NumPy entraîné et sauvegardé.")
    print(f"RMSE du modèle : CAD {metriques['rmse_modele']:,.0f}")
    print(f"RMSE de la référence : CAD {metriques['rmse_reference']:,.0f}")
    print(f"R² du modèle : {metriques['r2_modele']:.3f}")


if __name__ == "__main__":
    # N'exécute l'entraînement que lorsque ce fichier est lancé directement.
    main()
```


### [tests/test_donnees.py](./tests/test_donnees.py)

13 tests : nettoyage, fichier absent, champs numériques et catégories, métadonnées et erreurs attendues. creer_donnees_exemple fabrique un petit DataFrame de test.

```python
"""Tests de nettoyage et de validation des saisies."""

import pandas as pd
import pytest

from donnees import (
    JeuDeDonnees,
    VariableCategorielle,
    VariableNumerique,
    creer_variables,
    valider_saisies,
)
from exceptions import DonneeInvalideError


def creer_donnees_exemple() -> pd.DataFrame:
    """Retourne quelques lignes au format du CSV CarDekho."""
    # Deux voitures distinctes fournissent des données valides à réutiliser dans les tests.
    return pd.DataFrame(
        [
            {
                "name": "Voiture A",
                "year": 2018,
                "selling_price": 500000,
                "km_driven": 30000,
                "fuel": "Petrol",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
            },
            {
                "name": "Voiture B",
                "year": 2015,
                "selling_price": 350000,
                "km_driven": 60000,
                "fuel": "Diesel",
                "seller_type": "Dealer",
                "transmission": "Manual",
                "owner": "Second Owner",
            },
        ]
    )


def test_nettoyer_donnees_supprime_les_doublons() -> None:
    """Les lignes entièrement répétées ne sont conservées qu'une fois."""
    donnees = creer_donnees_exemple()
    # Ajoute volontairement une copie identique de la première voiture.
    donnees = pd.concat([donnees, donnees.iloc[[0]]], ignore_index=True)

    # Le nettoyage doit retirer le doublon et garder les deux voitures uniques.
    propres = JeuDeDonnees("voitures.csv").nettoyer(donnees)

    assert len(propres) == 2


def test_nettoyer_donnees_retire_les_lignes_invalides() -> None:
    """Les champs numériques illisibles sont écartés."""
    donnees = creer_donnees_exemple()
    # Force la colonne à accepter du texte, puis insère une valeur illisible.
    donnees["selling_price"] = donnees["selling_price"].astype(object)
    donnees.loc[0, "selling_price"] = "inconnu"

    # La ligne invalide est retirée; l'autre demeure.
    propres = JeuDeDonnees("voitures.csv").nettoyer(donnees)

    assert len(propres) == 1


def test_nettoyer_donnees_signale_une_colonne_absente() -> None:
    """Une structure de CSV différente est signalée clairement."""
    # Un CSV incomplet doit échouer avant que le code utilise une colonne absente.
    donnees = creer_donnees_exemple().drop(columns=["fuel"])
    jeu = JeuDeDonnees("voitures.csv")

    with pytest.raises(DonneeInvalideError, match="Colonnes manquantes"):
        jeu.nettoyer(donnees)


def test_charger_signale_un_fichier_absent(tmp_path) -> None:
    """Le chargement d'un chemin inexistant lève une erreur précise."""
    # tmp_path est un dossier temporaire isolé créé par pytest.
    jeu = JeuDeDonnees(str(tmp_path / "absent.csv"))

    with pytest.raises(FileNotFoundError, match="introuvable"):
        jeu.charger()


def test_variable_numerique_accepte_les_limites() -> None:
    """Les deux extrémités de l'intervalle sont permises."""
    annee = VariableNumerique("year", "Année", 1992, 2020, entier=True)

    # Les bornes minimale et maximale sont incluses dans l'intervalle permis.
    assert annee.valider("1992") == 1992
    assert annee.valider("2020") == 2020


def test_variable_numerique_refuse_une_saisie_vide() -> None:
    """Une valeur vide affiche une erreur de validation."""
    annee = VariableNumerique("year", "Année", 1992, 2020, entier=True)

    # pytest vérifie à la fois le type d'erreur et son message.
    with pytest.raises(DonneeInvalideError, match="obligatoire"):
        annee.valider(" ")


def test_variable_numerique_refuse_un_texte() -> None:
    """Une valeur non numérique ne passe pas la validation."""
    annee = VariableNumerique("year", "Année", 1992, 2020, entier=True)

    # Un texte qui ne peut pas devenir un nombre doit être refusé.
    with pytest.raises(DonneeInvalideError, match="doit être un nombre"):
        annee.valider("deux mille")


def test_variable_numerique_refuse_une_valeur_hors_intervalle() -> None:
    """Une valeur hors de l'intervalle autorisé est refusée."""
    annee = VariableNumerique("year", "Année", 1992, 2020, entier=True)

    # L'année 2021 dépasse la borne maximale configurée à 2020.
    with pytest.raises(DonneeInvalideError, match="entre 1992 et 2020"):
        annee.valider("2021")


def test_variable_numerique_refuse_une_annee_decimale() -> None:
    """L'année et le kilométrage doivent être des nombres entiers."""
    annee = VariableNumerique("year", "Année", 1992, 2020, entier=True)

    # Le champ année est entier; une fraction ne doit pas être tronquée.
    with pytest.raises(DonneeInvalideError, match="nombre entier"):
        annee.valider("2018.5")


def test_variable_categorielle_accepte_un_choix_existant() -> None:
    """Une catégorie offerte est retournée sans modification."""
    carburant = VariableCategorielle("fuel", "Carburant", ["Diesel", "Petrol"])

    # Confirme qu'un des choix autorisés est retourné tel quel.
    assert carburant.valider("Petrol") == "Petrol"


def test_variable_categorielle_refuse_un_choix_inconnu() -> None:
    """Une catégorie absente de la liste est refusée."""
    carburant = VariableCategorielle("fuel", "Carburant", ["Diesel", "Petrol"])

    # « Hydrogène » n'est pas parmi les choix appris dans les données.
    with pytest.raises(DonneeInvalideError, match="valide"):
        carburant.valider("Hydrogène")


def test_valider_saisies_signale_un_champ_manquant() -> None:
    """La validation complète refuse un champ oublié."""
    variables = [VariableNumerique("year", "Année", 1992, 2020, entier=True)]

    # Un dictionnaire vide ne fournit pas l'année obligatoire.
    with pytest.raises(DonneeInvalideError, match="obligatoire"):
        valider_saisies(variables, {})


def test_creer_variables_lit_les_metadonnees() -> None:
    """Les métadonnées produisent un validateur numérique et un catégoriel."""
    # Les métadonnées décrivent un champ numérique et un champ catégoriel.
    metadonnees = {
        "variables": [
            {
                "nom": "year",
                "etiquette": "Année",
                "type": "numerique",
                "minimum": 1992,
                "maximum": 2020,
                "entier": True,
            },
            {
                "nom": "fuel",
                "etiquette": "Carburant",
                "type": "categorielle",
                "valeurs": ["Diesel", "Petrol"],
            },
        ]
    }

    # Le type de chaque validateur est choisi depuis ces informations.
    variables = creer_variables(metadonnees)

    # Chaque validateur applique ensuite ses propres règles.
    assert variables[0].valider("2018") == 2018
    assert variables[1].valider("Petrol") == "Petrol"
```


### [tests/test_modele.py](./tests/test_modele.py)

4 tests : vérifient la RMSE, le plancher à zéro, la conservation d'un prix positif, puis l'entraînement, les fichiers générés, le chargement et une prédiction.

```python
"""Tests des calculs et du modèle sauvegardé."""

from itertools import product

import numpy as np
import pytest

from donnees import JeuDeDonnees
from modele import calculer_rmse_numpy, ModeleVoitures


@pytest.mark.parametrize(
    ("interception", "attendu"),
    [(-25.0, 0.0), (1_250.0, 1_250.0)],
)
def test_predire_bloque_les_prix_negatifs_sans_modifier_les_positifs(
    tmp_path,
    interception: float,
    attendu: float,
) -> None:
    """Un prix calculé négatif devient zéro; un prix positif reste inchangé."""
    modele = ModeleVoitures(
        JeuDeDonnees("donnees_inutilisees.csv"),
        str(tmp_path / "modele.npz"),
        str(tmp_path / "metadonnees.json"),
        str(tmp_path / "exploration.png"),
    )
    modele._colonnes = [
        "year",
        "km_driven",
        "fuel_Diesel",
        "fuel_Petrol",
        "seller_type_Dealer",
        "seller_type_Individual",
        "transmission_Automatic",
        "transmission_Manual",
        "owner_First Owner",
        "owner_Second Owner",
    ]
    modele._moyennes = np.zeros(len(modele._colonnes))
    modele._ecarts_types = np.ones(len(modele._colonnes))
    modele._coefficients = np.zeros(len(modele._colonnes) + 1)
    modele._coefficients[0] = interception

    entrees = {
        "year": 2018,
        "km_driven": 30000,
        "fuel": "Petrol",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
    }

    assert modele.predire(entrees) == attendu


def test_rmse_numpy_retourne_la_bonne_valeur() -> None:
    """La métrique vectorisée correspond à l'erreur attendue."""
    # Deux prix réels et leurs estimations servent à calculer une RMSE connue.
    reel = np.array([3.0, 5.0])
    predit = np.array([2.0, 7.0])

    # La différence quadratique moyenne vaut 2,5; sa racine est la RMSE.
    assert calculer_rmse_numpy(reel, predit) == pytest.approx(np.sqrt(2.5))


def test_modele_entraine_et_sauvegarde_les_metadonnees(tmp_path) -> None:
    """Le modèle réel s'entraîne, sauvegarde ses fichiers et peut prédire."""
    # Les artefacts du test restent isolés du dossier du projet.
    modele = ModeleVoitures(
        JeuDeDonnees("data/voitures.csv"),
        str(tmp_path / "modele.npz"),
        str(tmp_path / "metadonnees.json"),
        str(tmp_path / "exploration.png"),
    )

    # Vérifie l'entraînement, le chargement des fichiers créés et une prédiction.
    metriques = modele.entrainer()
    metadonnees = modele.charger()
    entrees = {
        "year": 2018,
        "km_driven": 30000,
        "fuel": "Petrol",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
    }

    prediction = modele.predire(entrees)

    # Les métriques doivent exister et les trois artefacts doivent être enregistrés.
    assert metriques["rmse_modele"] > 0
    assert metriques["rmse_reference"] > 0
    assert (tmp_path / "modele.npz").is_file()
    assert (tmp_path / "metadonnees.json").is_file()
    assert (tmp_path / "exploration.png").is_file()
    # Vérifie aussi les informations clés et qu'un prix raisonnable est retourné.
    assert metadonnees["donnees"]["lignes_apres_nettoyage"] >= 500
    assert metadonnees["modele"] == "Régression linéaire avec NumPy"
    assert metadonnees["monnaie"] == "CAD"
    assert 100 < prediction < 100_000

    # Essaie toutes les catégories avec les valeurs numériques minimale et maximale.
    variables = {info["nom"]: info for info in metadonnees["variables"]}
    bornes_annee = (
        variables["year"]["minimum"],
        variables["year"]["maximum"],
    )
    bornes_kilometrage = (
        variables["km_driven"]["minimum"],
        variables["km_driven"]["maximum"],
    )
    choix = [
        variables[nom]["valeurs"]
        for nom in ("fuel", "seller_type", "transmission", "owner")
    ]
    for annee in bornes_annee:
        for kilometrage in bornes_kilometrage:
            for carburant, vendeur, transmission, proprietaire in product(*choix):
                caracteristiques = {
                    "year": annee,
                    "km_driven": kilometrage,
                    "fuel": carburant,
                    "seller_type": vendeur,
                    "transmission": transmission,
                    "owner": proprietaire,
                }
                assert modele.predire(caracteristiques) >= 0
```


### [tests/test_monnaie.py](./tests/test_monnaie.py)

1 test : vérifie que 100 000 INR sont converties en 1 529 CAD; pytest.approx accepte les arrondis flottants.

```python
"""Tests de conversion des prix."""

import pytest

from monnaie import convertir_inr_vers_cad


def test_convertir_inr_vers_cad() -> None:
    """Le taux choisi convertit un prix INR en montant CAD."""
    # 100 000 INR × 0,01529 CAD par INR donne 1 529 CAD.
    assert convertir_inr_vers_cad(100_000) == pytest.approx(1_529)
```


### [tests/test_interface.py](./tests/test_interface.py)

1 test : utilise Agg pour ne pas ouvrir de fenêtre, remplace le modèle par FauxModele, vérifie le placement des libellés, le résultat affiché et l’historique.

```python
"""Vérification locale des widgets et de l'historique Matplotlib."""

import matplotlib
# Le test vérifie les widgets sans ouvrir de fenêtre graphique.
matplotlib.use("Agg")

import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.text import Text

from interface import Application


class FauxModele:
    def predire(self, caracteristiques: dict[str, object]) -> float:
        # Une valeur fixe rend le test indépendant du modèle réel.
        return 12_345.67


def test_interface_affiche_le_prix_cad_et_enregistre_l_historique(tmp_path) -> None:
    """Une prédiction valide apparaît en CAD et est ajoutée au CSV."""
    # Métadonnées minimales : elles suffisent pour créer les champs de l'interface.
    metadonnees = {
        "variables": [
            {
                "nom": "year",
                "etiquette": "Année",
                "type": "numerique",
                "minimum": 1992,
                "maximum": 2020,
                "entier": True,
            },
            {
                "nom": "km_driven",
                "etiquette": "Kilomètres",
                "type": "numerique",
                "minimum": 1,
                "maximum": 806599,
                "entier": True,
            },
            {
                "nom": "fuel",
                "etiquette": "Carburant",
                "type": "categorielle",
                "valeurs": ["Diesel", "Petrol"],
            },
            {
                "nom": "seller_type",
                "etiquette": "Vendeur",
                "type": "categorielle",
                "valeurs": ["Dealer", "Individual"],
            },
            {
                "nom": "transmission",
                "etiquette": "Transmission",
                "type": "categorielle",
                "valeurs": ["Automatic", "Manual"],
            },
            {
                "nom": "owner",
                "etiquette": "Propriétaires",
                "type": "categorielle",
                "valeurs": ["First Owner", "Second Owner"],
            },
        ],
        "prix_observes": [5000.0, 10000.0],
    }
    # Le CSV temporaire évite de modifier l'historique du vrai projet.
    chemin_historique = str(tmp_path / "historique.csv")
    application = Application(FauxModele(), metadonnees, chemin_historique)

    # Dessine une fois pour que le moteur Matplotlib calcule les dimensions des textes.
    application._figure.canvas.draw()
    renderer = application._figure.canvas.get_renderer()
    # Vérifie que les libellés Année et Kilomètres restent dans leurs axes.
    for nom, etiquette in (("year", "Année"), ("km_driven", "Kilomètres")):
        champ = application._champs_numeriques[nom]
        boite = champ.ax.get_window_extent(renderer)
        titre = next(
            texte
            for texte in champ.ax.get_children()
            if isinstance(texte, Text) and texte.get_text() == etiquette
        ).get_window_extent(renderer)
        assert champ.label.get_text() == ""
        assert champ.ax.get_title(loc="left") == etiquette
        assert boite.x0 <= titre.x0 < titre.x1 <= boite.x1

    # Vérifie le chemin de prédiction complet avec les valeurs initiales valides.
    application._predire()

    # Le résultat visible et la ligne écrite doivent contenir le même montant CAD.
    historique = pd.read_csv(chemin_historique)
    assert application._resultat.get_text() == "Prix estimé : CAD 12,346"
    assert historique.loc[0, "prix_estime_CAD"] == pytest.approx(12_345.67)
    plt.close(application._figure)
```


### [.github/workflows/tests.yml](./.github/workflows/tests.yml)

GitHub Actions exécute les tests sur push et pull request avec Python 3.12. La commande pytest lance aussi le test d’interface; --source omet seulement interface.py du calcul de couverture.

```yaml
name: Tests

on:
  push:
  pull_request:

jobs:
  tests:
    runs-on: ubuntu-latest
    steps:
      - name: Récupérer le projet
        uses: actions/checkout@v4
      - name: Installer Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Installer les dépendances
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install -r requirements-dev.txt
      - name: Tester le projet
        run: coverage run --source=donnees,exceptions,modele,monnaie -m pytest
      - name: Afficher la couverture
        run: coverage report -m
```


## 4. Le parcours du modèle, en cinq phrases

1. Pandas nettoie le CSV et NumPy mélange les lignes de façon reproductible.
2. Le prix cible passe d’INR à CAD; les données sont séparées en entraînement et test.
3. `get_dummies` transforme les catégories; la normalisation utilise seulement l’entraînement.
4. `numpy.linalg.lstsq` apprend les coefficients; les prédictions test sont comparées à la moyenne et mesurées avec RMSE et R².
5. Le modèle et les métadonnées sont sauvegardés; l’interface les recharge pour prédire sans réentraîner à chaque ouverture.

## 5. Questions probables

- **Pourquoi une référence?** Pour voir si le modèle fait mieux qu’une prédiction constante de la moyenne.
- **Pourquoi une RMSE?** Elle est exprimée dans l’unité du prix, CAD, et pénalise les grosses erreurs.
- **R² = 0,398 veut-il dire 39,8 % de prédictions exactes?** Non; c’est une mesure de la variation expliquée, pas un taux d’exactitude.
- **Pourquoi la graine 42?** Pour reproduire la même séparation entraînement/test.
- **Quel est le rôle de l’IA?** Elle a proposé des pistes; l’équipe les a adaptées aux contraintes et vérifiées. Les membres restent responsables du code.

Il y a 19 tests. La couverture locale mesurée est 91 %. Dans le workflow CI, tous les tests sont lancés, mais `--source` n’inclut pas `interface.py` dans le calcul de couverture.
