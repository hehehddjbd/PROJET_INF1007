"""Conversion indicative des prix de roupies indiennes en dollars canadiens."""


# Taux fixe pour des résultats reproductibles hors ligne.
TAUX_CAD_PAR_INR = 0.01529
DATE_TAUX = "2026-11-17"
SOURCE_TAUX = "Banque du Canada, série FXINRCAD"


def convertir_inr_vers_cad(prix_inr: float) -> float:
    """Convertit un prix INR au taux fixe indiqué dans le projet."""
    # Multiplier par le taux convertit directement le montant en CAD.
    return float(prix_inr) * TAUX_CAD_PAR_INR
