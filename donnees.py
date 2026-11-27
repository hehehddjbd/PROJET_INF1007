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
