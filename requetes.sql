-- Requêtes lancées par analyse.py sur une base SQLite créée depuis data/matchs.csv.
-- Chaque bloc commence par "-- nom: ..." et son résultat devient une table.

-- nom: vue_lignes
-- Une ligne par équipe et par match : plus simple à agréger que domicile / extérieur.
CREATE VIEW lignes AS
SELECT saison, journee, date, domicile AS equipe, exterieur AS adversaire,
       1 AS a_domicile, buts_dom AS bp, buts_ext AS bc
FROM matchs WHERE buts_dom IS NOT NULL
UNION ALL
SELECT saison, journee, date, exterieur, domicile, 0, buts_ext, buts_dom
FROM matchs WHERE buts_dom IS NOT NULL;

-- nom: classement
-- Classement de la saison en cours, pénalités comprises.
-- Départage simplifié : points, différence de buts, buts marqués.
WITH totaux AS (
    SELECT l.equipe,
           COUNT(*) AS joues,
           SUM(bp > bc) AS gagnes,
           SUM(bp = bc) AS nuls,
           SUM(bp < bc) AS perdus,
           SUM(bp) AS bp,
           SUM(bc) AS bc,
           SUM(CASE WHEN bp > bc THEN 3 WHEN bp = bc THEN 1 ELSE 0 END)
               - COALESCE(MAX(p.penalite), 0) AS points
    FROM lignes l
    LEFT JOIN penalites p ON p.equipe = l.equipe
    WHERE saison = (SELECT MAX(saison) FROM matchs)
    GROUP BY l.equipe
)
SELECT RANK() OVER (ORDER BY points DESC, bp - bc DESC, bp DESC) AS rang,
       totaux.*, bp - bc AS diff
FROM totaux
ORDER BY rang;

-- nom: forme
-- Les cinq derniers résultats de chaque équipe, du plus ancien au plus récent.
WITH classes AS (
    SELECT equipe, date,
           CASE WHEN bp > bc THEN 'V' WHEN bp = bc THEN 'N' ELSE 'D' END AS resultat,
           ROW_NUMBER() OVER (PARTITION BY equipe ORDER BY date DESC) AS recence
    FROM lignes
    WHERE saison = (SELECT MAX(saison) FROM matchs)
)
SELECT equipe, resultat, recence FROM classes
WHERE recence <= 5
ORDER BY equipe, recence DESC;

-- nom: domicile
-- Part des victoires à domicile et à l'extérieur, saison par saison.
SELECT saison,
       COUNT(*) AS matchs,
       ROUND(100.0 * SUM(bp > bc) / COUNT(*), 1) AS victoires_dom,
       ROUND(100.0 * SUM(bp = bc) / COUNT(*), 1) AS nuls,
       ROUND(100.0 * SUM(bp < bc) / COUNT(*), 1) AS victoires_ext,
       ROUND(AVG(bp + bc), 2) AS buts_par_match
FROM lignes
WHERE a_domicile = 1
GROUP BY saison
ORDER BY saison;
