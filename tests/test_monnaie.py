"""Tests de conversion des prix."""

import pytest

from monnaie import convertir_inr_vers_cad


def test_convertir_inr_vers_cad() -> None:
    """Le taux choisi convertit un prix INR en montant CAD."""
    # 100 000 INR × 0,01529 CAD par INR donne 1 529 CAD.
    assert convertir_inr_vers_cad(100_000) == pytest.approx(1_529)
