-- Verificación SQL de calidad de datos (debe reproducir bitácora #5 y #9)
SELECT 'eligibilities: nct_id repetidos' AS verificacion,
       count(*) - count(DISTINCT nct_id) AS n
FROM ctgov.eligibilities
UNION ALL
SELECT 'designs: nct_id repetidos', count(*) - count(DISTINCT nct_id) FROM ctgov.designs
UNION ALL
SELECT 'studies: término anterior al inicio', count(*)
FROM ctgov.studies WHERE completion_date < start_date
UNION ALL
SELECT 'studies: terminados sin motivo', count(*)
FROM ctgov.studies
WHERE overall_status = 'TERMINATED' AND nullif(trim(why_stopped), '') IS NULL;
