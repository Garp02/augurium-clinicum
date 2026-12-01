-- Duplicados exactos de descripción detallada dentro de la cohorte (H26 / D7)
SELECT md5(lower(regexp_replace(description, '\s+', ' ', 'g'))) AS huella,
       count(*)     AS n,
       list(nct_id) AS estudios
FROM ctgov.detailed_descriptions
WHERE nct_id IN (SELECT nct_id FROM oro.cohorte_replicacion)
GROUP BY huella
HAVING count(*) > 1
ORDER BY n DESC;
