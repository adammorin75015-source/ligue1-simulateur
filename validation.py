"""Choisit les réglages puis mesure le modèle sur des saisons jamais utilisées pour le régler.

Réglage : 2017-18 à 2022-23. Test : 2023-24, 2024-25 et 2025-26.
Chaque semaine, le modèle est réentraîné avec les seuls matchs déjà joués.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modele import ModeleButs, ajouter_elo, ajouter_promus, simuler_saison

DOSSIER = Path(__file__).parent / "data"
REGLAGE = range(2017, 2023)
TEST = range(2023, 2026)
GRILLE = list(itertools.product([180, 365, 730], [0.01, 0.03, 0.1, 0.3], [5, 10, 20, 30]))


def issue(m):
    """0 = victoire à domicile, 1 = nul, 2 = victoire à l'extérieur."""
    return np.select([m.buts_dom > m.buts_ext, m.buts_dom == m.buts_ext], [0, 1], 2)


def predire_semaines(matchs, saison, demi_vie, alpha, avec_elo=True):
    joues = matchs[(matchs.saison == saison) & matchs.buts_dom.notna()]
    semaines = pd.to_datetime(joues.date).dt.to_period("W")
    morceaux = []
    for _, groupe in joues.groupby(semaines):
        modele = ModeleButs(demi_vie, alpha, avec_elo).entrainer(matchs, groupe.date.min())
        probas = pd.DataFrame(modele.probabilites(groupe), index=groupe.index,
                              columns=["p1", "pn", "p2"])
        probas["l_dom"], probas["l_ext"] = modele.buts_attendus(groupe)
        morceaux.append(probas)
    return joues.join(pd.concat(morceaux))


def repere(matchs, predictions):
    """Repère naïf : fréquences 1 / N / 2 des saisons précédentes, identiques pour tous."""
    sortie = np.zeros((len(predictions), 3))
    for saison in predictions.saison.unique():
        passe = matchs[(matchs.saison < saison) & matchs.buts_dom.notna()]
        sortie[(predictions.saison == saison).to_numpy()] = (
            np.bincount(issue(passe), minlength=3) / len(passe))
    return sortie


def perte(probas, reel):
    """Log-loss de chaque match : plus c'est bas, mieux c'est."""
    return -np.log(probas[np.arange(len(reel)), reel])


def main():
    matchs = ajouter_promus(pd.read_csv(DOSSIER / "matchs.csv"))
    avec_elo = {k: ajouter_elo(matchs, k) for k in {k for *_, k in GRILLE}}
    taches = [(d, a, k, s) for d, a, k in GRILLE for s in REGLAGE]
    essais = Parallel(n_jobs=8)(
        delayed(predire_semaines)(avec_elo[k], s, d, a) for d, a, k, s in taches)

    scores = {}
    for (*cle, _), p in zip(taches, essais):
        scores.setdefault(tuple(cle), []).append(
            perte(p[["p1", "pn", "p2"]].to_numpy(), issue(p)))
    tableau = {cle: np.concatenate(v).mean() for cle, v in scores.items()}
    for (d, a, k), v in sorted(tableau.items(), key=lambda x: x[1])[:12]:
        print(f"demi-vie {d:>4} j, alpha {a:<5} K {k}  log-loss {v:.4f}")
    demi_vie, alpha, k = min(tableau, key=tableau.get)
    print(f"Réglage retenu : demi-vie {demi_vie}, alpha {alpha}, K {k} (à reporter dans modele.py)")

    matchs = avec_elo[k]
    test = pd.concat(Parallel(n_jobs=3)(
        delayed(predire_semaines)(matchs, s, demi_vie, alpha) for s in TEST))
    probas, reel = test[["p1", "pn", "p2"]].to_numpy(), issue(test)
    base = repere(matchs, test)
    gain = perte(base, reel) - perte(probas, reel)
    tirages = np.random.default_rng(1).choice(gain, (5000, len(gain))).mean(axis=1)

    # Calibration : quand le modèle annonce 40 %, est-ce que ça arrive 40 % du temps ?
    annonce, arrive = probas.ravel(), np.eye(3)[reel].ravel()
    tranche = np.minimum((annonce * 10).astype(int), 7)
    calibration = [{"annonce": annonce[tranche == t].mean(), "observe": arrive[tranche == t].mean(),
                    "n": int((tranche == t).sum())} for t in range(8) if (tranche == t).sum() >= 20]

    # Même exercice que pour la saison en cours : on s'arrête après 14 journées et on simule.
    retrospective = []
    for saison in TEST:
        s = matchs[matchs.saison == saison].copy()
        vraie = simuler_saison(None, s, n=1)
        final = dict(zip(vraie[0], vraie[2][0]))
        coupe = s[s.journee > 14].date.min()
        s.loc[s.date >= coupe, ["buts_dom", "buts_ext"]] = np.nan
        clubs, _, rangs = simuler_saison(
            ModeleButs(demi_vie, alpha).entrainer(matchs, coupe), s, n=5000)
        for i, club in enumerate(clubs):
            retrospective.append({"saison": saison, "equipe": club, "rang_final": int(final[club]),
                                  "titre": (rangs[:, i] == 1).mean(),
                                  "top4": (rangs[:, i] <= 4).mean(),
                                  "releg": (rangs[:, i] >= 17).mean()})

    resultat = {
        "demi_vie": demi_vie, "alpha": alpha, "k": k, "n_test": len(test),
        "perte_modele": perte(probas, reel).mean(), "perte_repere": perte(base, reel).mean(),
        "gain_bas": np.quantile(tirages, .025), "gain_haut": np.quantile(tirages, .975),
        "exactitude_modele": (probas.argmax(1) == reel).mean(),
        "exactitude_repere": (base.argmax(1) == reel).mean(),
        "calibration": calibration, "retrospective": retrospective,
    }
    (DOSSIER / "validation.json").write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultat.items() if k != "retrospective"}, default=float, indent=1))
    r = pd.DataFrame(retrospective)
    print(r[(r.rang_final <= 4) | (r.rang_final >= 17)].sort_values(["saison", "rang_final"]).round(2).to_string())


if __name__ == "__main__":
    main()
