# Ligue 1 2026-27 : où finira chaque club ?

Ce projet estime les chances de titre, de top 4 et de relégation de chaque club de Ligue 1. Il apprend sur les matchs joués depuis 2014, puis simule 20 000 fois la fin de la saison.

La page `docs/index.html` place chaque club sur un terrain selon ses points prévus. Elle permet aussi :

- d'imposer les résultats de la prochaine journée et de voir la fin de saison changer ;
- d'ouvrir la fiche d'un club, avec l'évolution de ses chances journée par journée ;
- de choisir une affiche et de voir la probabilité de chaque score.

## Résultats

Le modèle a été testé sur 918 matchs (2023-24 à 2025-26) qui n'ont pas servi à le régler.

| Méthode | Log-loss (plus bas = mieux) | Bon résultat |
|---|---|---|
| Fréquences moyennes | 1,069 | 44 % |
| Elo seul | 1,001 | 52 % |
| Poisson seul | 1,006 | 52 % |
| **Poisson + Elo (retenu)** | **1,002** | **52 %** |
| Poisson + Elo + Dixon-Coles | 1,003 | 52 % |

Le modèle bat nettement les fréquences moyennes : l'écart de log-loss est compris entre 0,042 et 0,092 (intervalle à 95 %, bootstrap sur les matchs). Il fait jeu égal avec l'Elo seul, l'écart n'est pas significatif. Je l'ai gardé parce qu'il prédit des scores, dont la simulation a besoin pour la différence de buts.

## Comment ça marche

1. `collecte.py` télécharge les scores, uniformise les noms des clubs et écrit `data/matchs.csv`.
2. `requetes.sql` calcule le classement, la forme et l'avantage du terrain dans SQLite.
3. `modele.py` estime une force d'attaque et de défense par club avec une régression de Poisson, et y ajoute le niveau Elo du club.
4. `validation.py` choisit les réglages sur 2017-2023, puis teste sur 2023-2026. Chaque semaine est prédite avec les seuls matchs déjà joués.
5. `comparaison.py` compare le modèle à l'Elo seul et à la correction de Dixon-Coles.
6. `analyse.py` vérifie le classement calculé contre le classement publié, simule la saison, puis écrit la page web et les fichiers pour Power BI.

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python collecte.py
python analyse.py
pytest
```

`python validation.py` refait le réglage et le test (environ 30 secondes).

## Limites

- Le modèle ne voit que les scores. Il ignore les blessures, les transferts et les changements d'entraîneur.
- Il suppose que les buts des deux équipes sont indépendants et que le niveau des clubs ne bouge plus jusqu'en mai. Les probabilités extrêmes sont donc sans doute trop tranchées.
- Le départage à égalité s'arrête à la différence de buts puis aux buts marqués, sans les confrontations directes.
- Il n'est pas comparé aux cotes des bookmakers, qui seraient un repère plus exigeant.

## Données

- [openfootball/football.json](https://github.com/openfootball/football.json), domaine public : saisons 2014-15 à 2025-26 et calendrier 2026-27.
- [Wikipédia](https://fr.wikipedia.org/wiki/Championnat_de_France_de_football_2026-2027), CC BY-SA 4.0 : scores récents et classement de contrôle.

Projet d'Adam Morin, BUT Sciences des Données (VCOD).
