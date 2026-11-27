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
