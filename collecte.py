"""Télécharge les résultats de Ligue 1, les nettoie et écrit data/matchs.csv.

Sources :
- openfootball/football.json (domaine public) : calendrier et scores depuis 2014 ;
- Wikipédia en français (CC BY-SA 4.0) : scores de la saison en cours, car
  openfootball est mis à jour avec retard.
"""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DOSSIER = Path(__file__).parent / "data"
BRUT = DOSSIER / "brut"
SAISONS = range(2014, 2027)          # 2014 = saison 2014-15
EN_COURS = 2026
URL_OPENFOOTBALL = "https://raw.githubusercontent.com/openfootball/football.json/master/{}/fr.1.json"
PAGE_WIKI = "Championnat_de_France_de_football_2026-2027"
URL_WIKI = "https://fr.wikipedia.org/w/index.php?action=raw&title=" + urllib.parse.quote(PAGE_WIKI)

# Un même club change de nom d'une saison ou d'une source à l'autre.
# On cherche un mot repère dans le nom. L'ordre compte : "paris fc" avant "paris".
REPERES = [
    ("gazélec", "GFC Ajaccio"), ("ajaccio", "AC Ajaccio"), ("auxerr", "Auxerre"),
    ("monaco", "Monaco"), ("nancy", "Nancy"), ("étienne", "Saint-Étienne"),
    ("amiens", "Amiens"), ("angers", "Angers"), ("clermont", "Clermont"),
    ("dijon", "Dijon"), ("guingamp", "Guingamp"), ("troyes", "Troyes"),
    ("lorient", "Lorient"), ("metz", "Metz"), ("nantes", "Nantes"),
    ("bordeaux", "Bordeaux"), ("havre", "Le Havre"), ("mans", "Le Mans"),
    ("lille", "Lille"), ("montpellier", "Montpellier"), ("nîmes", "Nîmes"),
    ("nice", "Nice"), ("lyon", "Lyon"), ("marseille", "Marseille"),
    ("paris fc", "Paris FC"), ("paris football club", "Paris FC"),
    ("paris saint-germain", "Paris SG"), ("lens", "Lens"),
    ("strasbourg", "Strasbourg"), ("bastia", "Bastia"), ("caen", "Caen"),
    ("brest", "Brest"), ("renn", "Rennes"), ("reims", "Reims"),
    ("toulouse", "Toulouse"), ("thonon", "Évian TG"),
]


def nom_court(nom):
    bas = nom.lower()
    for repere, court in REPERES:
        if repere in bas:
            return court
    raise ValueError(f"Club inconnu : {nom}")


def telecharger(url):
    requete = urllib.request.Request(url, headers={"User-Agent": "ligue1-simulateur"})
    with urllib.request.urlopen(requete, timeout=60) as reponse:
        return reponse.read().decode("utf-8")


def lire_score(score):
    """openfootball écrit {'ft': [2, 1]}, ou directement [0, 0] pour certains 0-0."""
    if isinstance(score, dict):
        score = score.get("ft")
    return tuple(score) if score else (None, None)


def lire_openfootball(texte, saison):
    lignes = []
    for m in json.loads(texte)["matches"]:
        buts_dom, buts_ext = lire_score(m.get("score"))
        lignes.append({
            "saison": saison,
            "journee": int(re.search(r"\d+", m["round"]).group()),
            "date": m["date"],
            "domicile": nom_court(m["team1"]),
            "exterieur": nom_court(m["team2"]),
            "buts_dom": buts_dom,
            "buts_ext": buts_ext,
        })
    return lignes


def lire_grille_wiki(texte):
    """Grille domicile (ligne) x extérieur (colonne) -> {(dom, ext): (buts, buts)}."""
    lignes = re.findall(r"\{\{Foot résultat\|\[\[(.+?)\]\]\|(.+?)\}\}", texte)
    clubs = [nom_court(nom) for nom, _ in lignes]
    scores = {}
    for dom, (_, cellules) in zip(clubs, lignes):
        cellules = cellules.split("|")
        assert len(cellules) == len(clubs), f"Ligne incomplète pour {dom}"
        for ext, cellule in zip(clubs, cellules):
            trouve = re.fullmatch(r"\s*(\d+)-(\d+)\s*", cellule)
            if trouve:
                scores[dom, ext] = int(trouve[1]), int(trouve[2])
    return scores


def lire_classement_wiki(texte):
    """Classement publié : sert à contrôler nos calculs et à lire les pénalités.

    La page contient aussi les classements domicile et extérieur, plus bas :
    on garde la première apparition de chaque club, celle du classement général.
    """
    colonnes = ["points", "joues", "gagnes", "nuls", "perdus", "bp", "bc"]
    resultat = {}
    for nom, chiffres, suite in re.findall(
            r"\{\{Foot classement\|\d+\|\[\[(.+?)\]\][^|]*((?:\|\d+){7})(.*)", texte):
        club = nom_court(nom)
        if club not in resultat:
            penalite = re.search(r"pén=(\d+)", suite)
            resultat[club] = dict(zip(colonnes, map(int, chiffres[1:].split("|"))))
            resultat[club]["penalite"] = int(penalite[1]) if penalite else 0
    return resultat


def main():
    BRUT.mkdir(parents=True, exist_ok=True)
    lignes = []
    for saison in SAISONS:
        code = f"{saison}-{(saison + 1) % 100:02d}"
        texte = telecharger(URL_OPENFOOTBALL.format(code))
        (BRUT / f"{code}.json").write_text(texte, encoding="utf-8")
        lignes += lire_openfootball(texte, saison)

    texte = telecharger(URL_WIKI)
    (BRUT / "wikipedia.txt").write_text(texte, encoding="utf-8")
    grille = lire_grille_wiki(texte)

    ajoutes = 0
    for m in lignes:
        if m["saison"] != EN_COURS:
            continue
        score = grille.get((m["domicile"], m["exterieur"]))
        if m["buts_dom"] is None and score:
            m["buts_dom"], m["buts_ext"] = score
            ajoutes += 1
        elif score and score != (m["buts_dom"], m["buts_ext"]):
            print("Désaccord entre sources :", m, score)

    # Nantes - Toulouse du 17/05/2026 : match arrêté, score de 0-0 entériné par la LFP.
    for m in lignes:
        if (m["saison"], m["domicile"], m["exterieur"]) == (2025, "Nantes", "Toulouse"):
            m["buts_dom"], m["buts_ext"] = 0, 0

    matchs = pd.DataFrame(lignes).astype({"buts_dom": "Int64", "buts_ext": "Int64"})
    matchs = matchs.sort_values(["date", "domicile"])
    matchs.to_csv(DOSSIER / "matchs.csv", index=False, encoding="utf-8")
    pd.DataFrame(lire_classement_wiki(texte)).T.rename_axis("equipe").to_csv(
        DOSSIER / "classement_officiel.csv", encoding="utf-8")
    print(f"{len(matchs)} matchs, dont {matchs.buts_dom.notna().sum()} joués "
          f"({ajoutes} scores ajoutés depuis Wikipédia)")


if __name__ == "__main__":
    main()
