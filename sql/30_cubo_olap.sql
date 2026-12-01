-- Cubo OLAP multidimensional con GROUP BY CUBE sobre la capa oro (H02)
SELECT study_type, phase, patrocinador_principal_clase,
       GROUPING(study_type, phase, patrocinador_principal_clase) AS nivel_agregacion,
       count(*)                 AS n_estudios,
       sum(terminado)           AS n_terminados,
       round(avg(terminado), 4) AS tasa_terminacion
FROM oro.tabla_replicacion
GROUP BY CUBE (study_type, phase, patrocinador_principal_clase)
HAVING count(*) >= 30
ORDER BY nivel_agregacion, n_estudios DESC;
