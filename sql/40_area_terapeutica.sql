-- Términos MeSH por estudio para construir indicadores de área terapéutica (H02 / H19)
SELECT nct_id, lower(mesh_term) AS termino_mesh, lower(mesh_type) AS tipo
FROM ctgov.browse_conditions
WHERE mesh_term IS NOT NULL;
