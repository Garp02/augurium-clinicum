-- Historial previo del patrocinador principal sin mirar al futuro (H02 / H19)
WITH lider AS (
    SELECT nct_id, lower(trim(name)) AS patrocinador
    FROM ctgov.sponsors
    WHERE upper(lead_or_collaborator) = 'LEAD' AND name IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY nct_id ORDER BY id) = 1
),
estudios AS (
    SELECT s.nct_id, l.patrocinador, s.study_first_submitted_date AS fecha_registro,
           s.completion_date, s.overall_status
    FROM ctgov.studies AS s
    JOIN lider AS l USING (nct_id)
    WHERE s.study_first_submitted_date IS NOT NULL
),
registros AS (
    SELECT nct_id,
           count(*) OVER (PARTITION BY patrocinador ORDER BY fecha_registro
                          RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
         - count(*) OVER (PARTITION BY patrocinador, fecha_registro) AS n_previos_registrados
    FROM estudios
),
cierres AS (
    SELECT patrocinador, completion_date AS fecha,
           count(*) OVER w                                           AS cum_cerrados,
           sum(CAST(overall_status = 'TERMINATED' AS INTEGER)) OVER w AS cum_terminados
    FROM estudios
    WHERE overall_status IN ('COMPLETED', 'TERMINATED') AND completion_date IS NOT NULL
    WINDOW w AS (PARTITION BY patrocinador ORDER BY completion_date
                 RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
SELECT e.nct_id,
       r.n_previos_registrados,
       coalesce(c.cum_cerrados, 0)
         - CASE WHEN e.completion_date < e.fecha_registro
                 AND e.overall_status IN ('COMPLETED', 'TERMINATED') THEN 1 ELSE 0 END AS n_previos_cerrados,
       coalesce(c.cum_terminados, 0)
         - CASE WHEN e.completion_date < e.fecha_registro
                 AND e.overall_status = 'TERMINATED' THEN 1 ELSE 0 END             AS n_previos_terminados
FROM estudios AS e
JOIN registros AS r USING (nct_id)
ASOF LEFT JOIN cierres AS c
  ON e.patrocinador = c.patrocinador AND e.fecha_registro > c.fecha;
