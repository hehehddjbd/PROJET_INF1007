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
