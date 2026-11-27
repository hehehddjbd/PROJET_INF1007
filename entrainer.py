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
