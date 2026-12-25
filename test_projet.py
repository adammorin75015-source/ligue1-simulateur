"""Lancer avec : pytest"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import modele
from collecte import lire_grille_wiki, lire_score, nom_court
from modele import ModeleButs, preparer, simuler_saison, trajectoires, un_nul_deux

DOSSIER = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def matchs():
    return preparer(pd.read_csv(DOSSIER / "matchs.csv"))


def test_noms_de_clubs():
    assert nom_court("Paris Football Club") == "Paris FC"
    assert nom_court("Paris Saint-Germain FC") == "Paris SG"
    with pytest.raises(ValueError):
        nom_court("Real Madrid")


def test_lecture_des_scores():
    assert lire_score({"ft": [2, 1]}) == (2, 1)
    assert lire_score([0, 0]) == (0, 0)
    assert lire_score(None) == (None, None)
    grille = "{{Foot résultat|[[RC Lens]]|XXX|2-1}}\n{{Foot résultat|[[LOSC Lille]]|J20|XXX}}"
    assert lire_grille_wiki(grille) == {("Lens", "Lille"): (2, 1)}


def test_calendrier_complet(matchs):
    for saison, m in matchs.groupby("saison"):
        n = m.domicile.nunique()
        assert len(m) == n * (n - 1), saison
        assert not m.duplicated(["domicile", "exterieur"]).any()


def test_probabilites():
    p = un_nul_deux(1.8, 0.9)
    assert sum(p) == pytest.approx(1)
    assert p[0] > p[2]


def test_le_modele_ne_voit_pas_le_futur(matchs):
    """Changer les scores futurs ne doit rien changer aux prévisions."""
    date = "2025-01-15"
    truque = matchs.copy()
    truque.loc[truque.date >= date, "buts_dom"] = 9
    truque = preparer(truque)
    a_prevoir = matchs[matchs.date >= date].head(20)
    np.testing.assert_allclose(
        ModeleButs().entrainer(matchs, date).probabilites(a_prevoir),
        ModeleButs().entrainer(truque, date).probabilites(a_prevoir))


def test_simulation(matchs):
    saison = matchs[matchs.saison == 2026]
    m = ModeleButs().entrainer(matchs, "2026-12-23")
    clubs, points, rangs = simuler_saison(m, saison, {"Marseille": 1}, n=500)
    assert (np.sort(rangs, axis=1) == np.arange(1, 19)).all()
    _, sans_penalite, _ = simuler_saison(m, saison, n=500)
    i = clubs.index("Marseille")
    assert (sans_penalite[:, i] - points[:, i] == 1).all()


def test_elo_a_somme_nulle(matchs):
    """Ce que le vainqueur gagne, le perdant le perd."""
    m = matchs[matchs.buts_dom.notna()]
    np.testing.assert_allclose(m.elo_dom + m.elo_ext, m.elo_apres_dom + m.elo_apres_ext)


def test_trajectoires(matchs):
    saison = matchs[matchs.saison == 2026]
    m = ModeleButs().entrainer(matchs, "2026-12-23")
    t = trajectoires(m, saison, {"Marseille": 1}, n=200)
    officiel = pd.read_csv(DOSSIER / "classement_officiel.csv").set_index("equipe")
    for club, (bas, milieu, haut) in t.items():
        # Après 14 journées jouées, aucune incertitude : on retrouve les points réels.
        assert bas[13] == milieu[13] == haut[13] == officiel.points[club]


def test_reglages_identiques_a_la_validation():
    v = json.loads((DOSSIER / "validation.json").read_text(encoding="utf-8"))
    assert (modele.DEMI_VIE, modele.ALPHA, modele.K) == (v["demi_vie"], v["alpha"], v["k"])
