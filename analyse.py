"""Assemble le tout : requêtes SQL, simulation de la saison, page web et fichiers Power BI."""
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from modele import ModeleButs, preparer, simuler_saison, trajectoires, un_nul_deux

ICI = Path(__file__).parent
DOSSIER = ICI / "data"
SIMULATIONS = 20_000


def lancer_sql(matchs, penalites):
    base = sqlite3.connect(":memory:")
    matchs.to_sql("matchs", base, index=False)
    penalites.to_sql("penalites", base, index=False)
    resultats = {}
    texte = (ICI / "requetes.sql").read_text(encoding="utf-8")
    for nom, requete in re.findall(r"-- nom: (\w+)\n(.*?;)\s*(?=-- nom:|\Z)", texte, re.S):
        if nom.startswith("vue_"):
            base.executescript(requete)
        else:
            resultats[nom] = pd.read_sql(requete, base)
    base.close()
    return resultats


def controler(classement, officiel):
    """Notre classement SQL doit être identique au classement publié.

    La colonne "perdus" n'est pas comparée : au 23/12/2026, Wikipédia affiche 8 défaites
    pour Strasbourg, alors que 14 matchs - 4 victoires - 1 nul = 9.
    """
    colonnes = ["points", "joues", "gagnes", "nuls", "bp", "bc"]
    a = classement.set_index("equipe")[colonnes].sort_index()
    b = officiel.set_index("equipe")[colonnes].sort_index()
    ecarts = a.compare(b) if a.index.equals(b.index) else "clubs différents"
    if len(ecarts):
        raise SystemExit(f"Classement calculé différent du classement publié :\n{ecarts}")


def historique(matchs, penalites, n=5000):
    """Refait la simulation après chaque journée, avec ce qu'on savait ce jour-là."""
    saison = matchs[matchs.saison == matchs.saison.max()]
    lignes = []
    for j in range(1, int(saison[saison.buts_dom.notna()].journee.max()) + 1):
        connu = saison.journee <= j
        coupe = (pd.Timestamp(saison[connu & saison.buts_dom.notna()].date.max())
                 + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        passe = saison.copy()
        passe.loc[~connu, ["buts_dom", "buts_ext"]] = np.nan
        clubs, _, rangs = simuler_saison(
            ModeleButs().entrainer(matchs, coupe), passe, penalites, n)
        lignes += [(j, club, (rangs[:, i] == 1).mean(), (rangs[:, i] <= 4).mean(),
                    (rangs[:, i] >= 17).mean()) for i, club in enumerate(clubs)]
    return pd.DataFrame(lignes, columns=["journee", "equipe", "titre", "top4", "relegation"])


def duels(modele, equipes):
    """Buts attendus pour toutes les affiches possibles, y compris celles déjà jouées."""
    paires = pd.DataFrame([(d, e) for d in equipes.equipe for e in equipes.equipe],
                          columns=["domicile", "exterieur"]).assign(
        saison=2026, promu_dom=0, promu_ext=0)
    dom, ext = modele.buts_attendus(paires)
    n = len(equipes)
    return {"dom": dom.reshape(n, n).round(3).tolist(), "ext": ext.reshape(n, n).round(3).tolist()}


def main():
    matchs = preparer(pd.read_csv(DOSSIER / "matchs.csv"))
    officiel = pd.read_csv(DOSSIER / "classement_officiel.csv")
    penalites = officiel[["equipe", "penalite"]]
    sql = lancer_sql(matchs, penalites)
    controler(sql["classement"], officiel)

    en_cours = matchs[matchs.saison == matchs.saison.max()]
    reste = en_cours[en_cours.buts_dom.isna()].sort_values(["date", "domicile"])
    dernier = en_cours[en_cours.buts_dom.notna()].date.max()
    modele = ModeleButs().entrainer(matchs, reste.date.min())
    retraits = dict(zip(penalites.equipe, penalites.penalite))
    clubs, points, rangs = simuler_saison(
        modele, en_cours, retraits, SIMULATIONS)

    projection = pd.DataFrame({
        "equipe": clubs,
        "points_prevus": points.mean(axis=0),
        "points_bas": np.quantile(points, .1, axis=0),
        "points_haut": np.quantile(points, .9, axis=0),
        "titre": (rangs == 1).mean(axis=0),
        "top4": (rangs <= 4).mean(axis=0),
        "barrage": (rangs == 16).mean(axis=0),
        "relegation": (rangs >= 17).mean(axis=0),
    })
    rang_equipe = pd.DataFrame(
        [(club, r, (rangs[:, i] == r).mean())
         for i, club in enumerate(clubs) for r in range(1, len(clubs) + 1)],
        columns=["equipe", "rang", "probabilite"])

    attendus_dom, attendus_ext = modele.buts_attendus(reste)
    reste = reste[["journee", "date", "domicile", "exterieur"]].assign(
        buts_dom_attendus=attendus_dom, buts_ext_attendus=attendus_ext)
    reste[["p_dom", "p_nul", "p_ext"]] = [
        un_nul_deux(a, b) for a, b in zip(attendus_dom, attendus_ext)]

    # Fichiers prêts à charger dans Power BI (séparateur ; et virgule décimale, format français).
    fr = {"index": False, "sep": ";", "decimal": ",", "encoding": "utf-8-sig"}
    dossier_bi = ICI / "powerbi"
    dossier_bi.mkdir(exist_ok=True)
    entiers = {"buts_dom": "Int64", "buts_ext": "Int64"}
    matchs.filter(["saison", "journee", "date", "domicile", "exterieur", "buts_dom", "buts_ext"]).astype(entiers).to_csv(dossier_bi / "fait_matchs.csv", **fr)
    reste.round(4).to_csv(dossier_bi / "fait_previsions.csv", **fr)
    rang_equipe.to_csv(dossier_bi / "fait_rangs.csv", **fr)
    (sql["classement"].astype({"bp": int, "bc": int, "diff": int})
        .merge(projection, on="equipe").round(4)
        .to_csv(dossier_bi / "dim_equipe.csv", **fr))

    forme = sql["forme"].groupby("equipe").resultat.agg("".join)
    equipes = sql["classement"].merge(projection, on="equipe")
    equipes["forme"] = equipes.equipe.map(forme)
    equipes["rangs"] = [
        rang_equipe[rang_equipe.equipe == e].probabilite.tolist() for e in equipes.equipe]
    equipes["elo"] = [modele.notes[e][1] for e in equipes.equipe]
    evolution = historique(matchs, retraits)
    evolution.to_csv(dossier_bi / "fait_evolution.csv", **fr)
    # Attaque et défense face à un adversaire moyen : moyenne des buts attendus contre les 17 autres.
    affiches = duels(modele, equipes)
    dom, ext = np.array(affiches["dom"]), np.array(affiches["ext"])
    hors_diagonale = ~np.eye(len(equipes), dtype=bool)
    autres = len(equipes) - 1
    equipes["attaque"] = ((dom + ext.T) * hors_diagonale).sum(axis=1) / (2 * autres)
    equipes["defense"] = ((ext + dom.T) * hors_diagonale).sum(axis=1) / (2 * autres)
    validation = json.loads((DOSSIER / "validation.json").read_text(encoding="utf-8"))
    donnees = {
        "maj": dernier, "simulations": SIMULATIONS,
        "penalites": {e: int(p) for e, p in zip(penalites.equipe, penalites.penalite) if p},
        "equipes": equipes.round(4).to_dict("records"),
        "reste": reste.round(4).to_dict("records"),
        "domicile": sql["domicile"].to_dict("records"),
        "validation": validation,
        "comparaison": json.loads((DOSSIER / "comparaison.json").read_text(encoding="utf-8")),
        "evolution": {e: g[["titre", "top4", "relegation"]].T.values.round(4).tolist()
                      for e, g in evolution.groupby("equipe")},
        "trajectoires": trajectoires(modele, en_cours, retraits),
        "duels": affiches,
        "joues": en_cours[en_cours.buts_dom.notna()][
            ["journee", "domicile", "exterieur", "buts_dom", "buts_ext"]].values.tolist(),
        "nb_matchs": int(matchs.buts_dom.notna().sum()),
    }
    page = (ICI / "gabarit.html").read_text(encoding="utf-8")
    contenu = json.dumps(donnees, ensure_ascii=False, default=float).replace("</", "<\\/")
    (ICI / "docs").mkdir(exist_ok=True)
    (ICI / "docs" / "index.html").write_text(
        page.replace("/*DONNEES*/null", contenu), encoding="utf-8")

    print(sql["domicile"].to_string(index=False))
    print(projection.sort_values("points_prevus", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
