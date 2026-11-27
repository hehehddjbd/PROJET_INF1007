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
