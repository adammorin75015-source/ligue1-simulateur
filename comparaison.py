"""Compare le modèle à deux méthodes classiques du football : Elo et Dixon-Coles.

Tous les réglages sont choisis sur 2017-2023, les scores affichés portent sur 2023-2026.
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from modele import ALPHA, DEMI_VIE, ajouter_elo, ajouter_promus, loi_poisson
from validation import DOSSIER, REGLAGE, TEST, issue, perte, predire_semaines, repere


def predire_elo(joues, saisons):
    """L'écart Elo devient une probabilité 1 / N / 2 grâce à une régression logistique."""
    X = ((joues.elo_dom - joues.elo_ext) / 100).to_numpy()[:, None]
    y, saison = issue(joues), joues.saison.to_numpy()
    return np.concatenate([
        LogisticRegression().fit(X[(saison < s) & (saison > 2014)], y[(saison < s) & (saison > 2014)])
        .predict_proba(X[saison == s]) for s in saisons])


def dixon_coles(buts_dom, buts_ext, rho):
    """Poisson corrigé sur les petits scores (0-0, 1-0, 0-1, 1-1)."""
    sortie = []
    for a, b in zip(buts_dom, buts_ext):
        s = np.outer(loi_poisson(a), loi_poisson(b))
        s[0, 0] *= 1 - a * b * rho
        s[0, 1] *= 1 + a * rho
        s[1, 0] *= 1 + b * rho
        s[1, 1] *= 1 - rho
        s /= s.sum()
        sortie.append((np.tril(s, -1).sum(), np.trace(s), np.triu(s, 1).sum()))
    return np.array(sortie)


def main():
    matchs = ajouter_promus(pd.read_csv(DOSSIER / "matchs.csv"))
    colonnes = ["p1", "pn", "p2"]
    saisons = [*REGLAGE, *TEST]

    # Elo seul : on choisit K sur les saisons de réglage.
    essais = {k: ajouter_elo(matchs, k).query("buts_dom.notna()") for k in (10, 20, 30, 40)}
    cible = issue(essais[10][essais[10].saison.isin(REGLAGE)])
    k_elo = min(essais, key=lambda k: perte(predire_elo(essais[k], REGLAGE), cible).mean())

    # Poisson seul (réglages trouvés de la même façon), puis Poisson + Elo.
    complet = ajouter_elo(matchs)
    taches = [(s, *r) for r in ((180, 0.01, False), (DEMI_VIE, ALPHA, True)) for s in saisons]
    morceaux = Parallel(n_jobs=8)(delayed(predire_semaines)(complet, *t) for t in taches)
    seul, retenu = pd.concat(morceaux[:len(saisons)]), pd.concat(morceaux[len(saisons):])
    reglage, test = retenu[retenu.saison.isin(REGLAGE)], retenu[retenu.saison.isin(TEST)]
    rho = min(np.arange(-0.15, 0.16, 0.03).round(2),
              key=lambda r: perte(dixon_coles(reglage.l_dom, reglage.l_ext, r), issue(reglage)).mean())
    print("Réglages retenus : K de l'Elo seul =", k_elo, "| rho =", rho)

    reel = issue(test)
    candidats = {
        "Fréquences moyennes": repere(matchs, test),
        "Elo seul": predire_elo(essais[k_elo], TEST),
        "Poisson seul": seul[seul.saison.isin(TEST)][colonnes].to_numpy(),
        "Poisson + Elo": test[colonnes].to_numpy(),
        "Poisson + Elo + Dixon-Coles": dixon_coles(test.l_dom, test.l_ext, rho),
    }
    resultat = [{"nom": nom, "perte": perte(q, reel).mean(), "exactitude": (q.argmax(1) == reel).mean()}
                for nom, q in candidats.items()]
    # L'écart avec l'Elo seul est-il plus grand que le hasard ? Bootstrap sur les matchs.
    ecart = perte(candidats["Elo seul"], reel) - perte(candidats["Poisson + Elo"], reel)
    tirages = np.random.default_rng(1).choice(ecart, (5000, len(ecart))).mean(axis=1)
    print("Elo seul moins Poisson + Elo, intervalle à 95 % :", np.quantile(tirages, [.025, .975]).round(4))
    print(pd.DataFrame(resultat).round(4).to_string(index=False))
    (DOSSIER / "comparaison.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
