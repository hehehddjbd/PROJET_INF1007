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
