"""Modèle de buts : régression de Poisson avec une force d'attaque et de défense par club.

buts attendus = exp(constante + avantage du terrain + attaque(équipe) + défense(adversaire)
                    + poids x écart de niveau Elo)

L'attaque et la défense décrivent la forme récente : un match perd la moitié de son poids
à chaque demi-vie. L'Elo résume le niveau général du club depuis 2014. Une pénalité (alpha)
évite de surinterpréter les clubs qui ont peu joué.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

BUTS_MAX = 10
# Réglages choisis par validation.py sur les saisons 2017-18 à 2022-23.
DEMI_VIE = 180
ALPHA = 0.03
K = 5
# Conventions habituelles de l'Elo, fixées sans réglage.
AVANTAGE_ELO, DEPART_ELO, PROMU_ELO = 60, 1500, 1400


def ajouter_promus(matchs):
    """Marque les clubs absents de Ligue 1 la saison précédente."""
    clubs = matchs.groupby("saison").domicile.agg(set)
    premiere = matchs.saison.min()

    def promu(saison, equipe):
        return int(saison > premiere and equipe not in clubs[saison - 1])

    return matchs.assign(
        promu_dom=[promu(s, e) for s, e in zip(matchs.saison, matchs.domicile)],
        promu_ext=[promu(s, e) for s, e in zip(matchs.saison, matchs.exterieur)],
    )


def ajouter_elo(matchs, k=K):
    """Ajoute le niveau Elo de chaque équipe avant et après chaque match joué.

    Le vainqueur prend des points au perdant, d'autant plus que le résultat est surprenant.
    Un promu démarre la saison à 1400. Les matchs doivent être triés par date.
    """
    notes, vus = {}, set()
    colonnes = np.full((len(matchs), 4), np.nan)
    for i, m in enumerate(matchs.itertuples()):
        if pd.isna(m.buts_dom):
            continue
        for club, promu in ((m.domicile, m.promu_dom), (m.exterieur, m.promu_ext)):
            if (m.saison, club) not in vus:
                vus.add((m.saison, club))
                if promu:
                    notes[club] = PROMU_ELO
                notes.setdefault(club, DEPART_ELO)
        d, e = notes[m.domicile], notes[m.exterieur]
        attendu = 1 / (1 + 10 ** (-(d + AVANTAGE_ELO - e) / 400))
        resultat = 0.5 * (1 + np.sign(m.buts_dom - m.buts_ext))
        gain = k * (resultat - attendu)
        notes[m.domicile], notes[m.exterieur] = d + gain, e - gain
        colonnes[i] = d, e, d + gain, e - gain
    return matchs.assign(elo_dom=colonnes[:, 0], elo_ext=colonnes[:, 1],
                         elo_apres_dom=colonnes[:, 2], elo_apres_ext=colonnes[:, 3])


def preparer(matchs, k=K):
    return ajouter_elo(ajouter_promus(matchs), k)


class ModeleButs:
    def __init__(self, demi_vie=DEMI_VIE, alpha=ALPHA, avec_elo=True):
        self.avec_elo = avec_elo
        self.demi_vie = demi_vie
        self.alpha = alpha

    def _variables(self, attaque, defense, terrain, ecart_elo):
        n, c = len(attaque), len(self.clubs)
        X = np.zeros((n, 2 * c + 2))
        for i, (a, d) in enumerate(zip(attaque, defense)):
            # Un club jamais vu garde des zéros : seul son niveau Elo compte.
            if a in self.clubs:
                X[i, self.clubs[a]] = 1
            if d in self.clubs:
                X[i, c + self.clubs[d]] = 1
        # Ces facteurs rendent la pénalité négligeable sur le terrain et sur l'Elo.
        X[:, 2 * c] = 10 * np.asarray(terrain)
        X[:, 2 * c + 1] = np.asarray(ecart_elo) / 20 * self.avec_elo
        return X

    def _deux_lignes_par_match(self, m, elo_dom, elo_ext):
        n = len(m)
        ecart = np.asarray(elo_dom) - np.asarray(elo_ext)
        return self._variables([*m.domicile, *m.exterieur], [*m.exterieur, *m.domicile],
                               np.r_[np.ones(n), np.zeros(n)], np.r_[ecart, -ecart])

    def entrainer(self, matchs, date):
        """N'utilise que les matchs joués strictement avant `date`."""
        passe = matchs[(matchs.date < date) & matchs.buts_dom.notna()]
        # Dernier niveau Elo connu de chaque club, avec la saison où il a été mesuré.
        self.notes = {}
        for s, d, e, nd, ne in zip(passe.saison, passe.domicile, passe.exterieur,
                                   passe.elo_apres_dom, passe.elo_apres_ext):
            self.notes[d], self.notes[e] = (s, nd), (s, ne)

        age = (pd.Timestamp(date) - pd.to_datetime(passe.date)).dt.days.to_numpy()
        # Au-delà de cinq demi-vies, un match pèse environ 3 % ou moins : on l'ignore.
        garde = age < 5 * self.demi_vie
        passe, age = passe[garde], age[garde]
        clubs = sorted(set(passe.domicile) | set(passe.exterieur))
        self.clubs = {club: i for i, club in enumerate(clubs)}
        poids = 0.5 ** (age / self.demi_vie)
        self.regression = PoissonRegressor(alpha=self.alpha, solver="newton-cholesky")
        self.regression.fit(
            self._deux_lignes_par_match(passe, passe.elo_dom, passe.elo_ext),
            np.r_[passe.buts_dom, passe.buts_ext].astype(float),
            sample_weight=np.r_[poids, poids])
        return self

    def niveau(self, club, saison, promu):
        vu, note = self.notes.get(club, (None, DEPART_ELO))
        return PROMU_ELO if promu and vu != saison else note

    def buts_attendus(self, matchs):
        dom = [self.niveau(*x) for x in zip(matchs.domicile, matchs.saison, matchs.promu_dom)]
        ext = [self.niveau(*x) for x in zip(matchs.exterieur, matchs.saison, matchs.promu_ext)]
        buts = self.regression.predict(self._deux_lignes_par_match(matchs, dom, ext))
        return buts[:len(matchs)], buts[len(matchs):]

    def probabilites(self, matchs):
        """Probabilités victoire domicile / nul / victoire extérieur, une ligne par match."""
        dom, ext = self.buts_attendus(matchs)
        return np.array([un_nul_deux(a, b) for a, b in zip(dom, ext)]).reshape(-1, 3)


def loi_poisson(moyenne):
    k = np.arange(1, BUTS_MAX + 1)
    termes = np.r_[1, np.cumprod(moyenne / k)] * np.exp(-moyenne)
    return termes / termes.sum()


def un_nul_deux(buts_dom, buts_ext):
    scores = np.outer(loi_poisson(buts_dom), loi_poisson(buts_ext))
    return np.tril(scores, -1).sum(), np.trace(scores), np.triu(scores, 1).sum()


def tirer_buts(modele, saison, n, hasard):
    """Garde les scores connus et tire au sort les autres. Deux tableaux n x matchs."""
    joue = saison.buts_dom.notna().to_numpy()
    buts_d = np.tile(saison.buts_dom.fillna(0).to_numpy(int), (n, 1))
    buts_e = np.tile(saison.buts_ext.fillna(0).to_numpy(int), (n, 1))
    if (~joue).any():
        attendus_d, attendus_e = modele.buts_attendus(saison[~joue])
        buts_d[:, ~joue] = hasard.poisson(attendus_d, (n, (~joue).sum()))
        buts_e[:, ~joue] = hasard.poisson(attendus_e, (n, (~joue).sum()))
    return buts_d, buts_e


def simuler_saison(modele, saison, penalites=None, n=20_000, graine=2026):
    """Rejoue n fois les matchs restants. Renvoie les points finaux et les rangs (n x clubs)."""
    hasard = np.random.default_rng(graine)
    clubs = sorted(set(saison.domicile))
    place = {club: i for i, club in enumerate(clubs)}
    dom = saison.domicile.map(place).to_numpy()
    ext = saison.exterieur.map(place).to_numpy()
    buts_d, buts_e = tirer_buts(modele, saison, n, hasard)

    points = np.zeros((n, len(clubs)))
    diff = np.zeros_like(points)
    marques = np.zeros_like(points)
    for j, (d, e) in enumerate(zip(dom, ext)):
        a, b = buts_d[:, j], buts_e[:, j]
        points[:, d] += 3 * (a > b) + (a == b)
        points[:, e] += 3 * (b > a) + (a == b)
        diff[:, d] += a - b
        diff[:, e] += b - a
        marques[:, d] += a
        marques[:, e] += b
    for club, retrait in (penalites or {}).items():
        points[:, place[club]] -= retrait

    # Départage simplifié : points, différence de buts, buts marqués, puis tirage au sort.
    # Le règlement regarde les confrontations directes avant les buts marqués.
    cle = points * 1e6 + diff * 1e3 + marques + hasard.random(points.shape) * 0.5
    rangs = (-cle).argsort(axis=1).argsort(axis=1) + 1
    return clubs, points, rangs


def trajectoires(modele, saison, penalites=None, n=4000, graine=2026):
    """Points cumulés par journée : réels, puis simulés (10e, 50e et 90e centiles)."""
    buts_d, buts_e = tirer_buts(modele, saison, n, np.random.default_rng(graine))
    journees = np.arange(1, saison.journee.max() + 1)
    sortie = {}
    for club in sorted(set(saison.domicile)):
        a_dom = (saison.domicile == club).to_numpy()
        a_ext = (saison.exterieur == club).to_numpy()
        signe = np.sign(buts_d - buts_e)
        gagnes = np.where(a_dom, signe, -signe)[:, a_dom | a_ext]
        points = np.select([gagnes > 0, gagnes == 0], [3, 1], 0)
        ordre = saison.journee.to_numpy()[a_dom | a_ext].argsort()
        cumul = points[:, ordre].cumsum(axis=1) - (penalites or {}).get(club, 0)
        sortie[club] = np.quantile(cumul, [.1, .5, .9], axis=0).round(1).tolist()
        assert cumul.shape[1] == len(journees)
    return sortie
