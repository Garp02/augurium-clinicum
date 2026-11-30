# Bitácora de calidad de datos

Cada hallazgo tiene cuatro elementos: el problema, el procedimiento con que se
detectó, la acción tomada con el número de registros afectados y el efecto sobre el resultado.
Se registran también los hallazgos que **no** modifican el resultado.

Aspectos por verificar: faltantes en palabras clave, descripciones y fechas; fechas
inconsistentes (término < inicio); identificadores repetidos en tablas de un renglón por
estudio; edades con formato no numérico; terminados sin motivo; vocabulario de terminación en
textos descriptivos (fuga de información).

| # | Fecha | Problema | Detección | Acción (registros afectados) | Efecto en el resultado |
|---|---|---|---|---|---|
| 1 | 2026-11-29 | Los valores de `overall_status` y `phase` en AACT están en mayúsculas (`TERMINATED`, `PHASE2`), no como en la referencia (`Terminated`, `Phase 2`) | Consulta de valores distintos | Se usan los valores actuales en `config.py` (0) | Ninguno |
| 2 | 2026-11-29 | Estudios sin sitios en `facilities` no tienen país principal por número de sitios | Diseño de `cohorte.pais_principal` | Respaldo con el primer país no removido de `countries`: se usó en 0 estudios (los estudios sin sitios tampoco tienen país); 19 946 estudios sin país quedan fuera en el paso 4 | Ninguno sobre la regla; sí reduce la cohorte |
| 3 | 2026-11-29 | Algunos `why_stopped` remiten a la descripción detallada (p. ej. NCT01787565: "See termination reason in detailed description."), por lo que ese texto contiene el motivo de terminación | Revisión de la muestra de validación | Pendiente: cuantificar con `config.VOCABULARIO_TERMINACION` | Posible fuga de información en Doc2Vec / PubMedBERT |
| 4 | 2026-11-29 | El 50 % de los estudios del paso 4 no tiene palabras clave o descripción detallada (44 747 sin palabras clave; 54 427 sin descripción) | `reportes/conteos_cohorte_replicacion.csv` | Se excluyen por el criterio 5 de la referencia (76 587) | La cohorte queda en 74 993 estudios |
