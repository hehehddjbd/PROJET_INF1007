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
