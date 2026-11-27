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
