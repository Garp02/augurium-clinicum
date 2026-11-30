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
| 3 | 2026-11-29 | Algunos `why_stopped` remiten a la descripción detallada (p. ej. NCT01787565: "See termination reason in detailed description."), por lo que ese texto contiene el motivo de terminación | Revisión de la muestra de validación | Cuantificado (2026-11-30): 233 estudios en AACT y 125 en la cohorte remiten a la descripción; ver hallazgo #10 para el vocabulario en los textos | Ver #10 |
| 4 | 2026-11-29 | El 50 % de los estudios del paso 4 no tiene palabras clave o descripción detallada (44 747 sin palabras clave; 54 427 sin descripción) | `reportes/conteos_cohorte_replicacion.csv` | Se excluyen por el criterio 5 de la referencia (76 587) | La cohorte queda en 74 993 estudios |
| 5 | 2026-11-30 | 73 estudios en AACT (4 en la cohorte) tienen fecha de término anterior a la de inicio | `limpieza.limpiar_tabla` (`reportes/conteos_limpieza.csv`) | Se conservan y se marcan con `fechas_inconsistentes` en `plata/studies` (73) | Ninguno sobre la cohorte; las variables de duración deben tratarlos |
| 6 | 2026-11-30 | Fechas de inicio inverosímiles (624 antes de 1990, 17 después de 2030; rango 1900-2099) | Rango de `start_date` | Ninguna: quedan fuera por el criterio 2 (inicio ≥ 2000) o 3 (término < 2019-06-01) (0 en la cohorte) | Ninguno |
| 7 | 2026-11-30 | AACT codifica "no aplica" como el texto `NA` en `phase` (242 309) y `allocation` (105 378), que pandas lee como faltante al pasar por CSV | Valores distintos por columna | Se homologa a `NOT_APPLICABLE`, distinto de `MISSING` (faltante real) | Evita confundir "no aplica" con faltante en las variables de fase y asignación |
| 8 | 2026-11-30 | Edades en texto ("18 Years", "6 Months") con 13 variantes de unidad | Expresión regular sobre `minimum_age` y `maximum_age` | Conversión a años: 573 719 y 325 587 convertidas, 0 no reconocidas; coinciden 100 % con `calculated_values` (`reportes/verificacion_edades.csv`) | Ninguno |
| 9 | 2026-11-30 | 3 555 estudios terminados en AACT (1 057 de los 8 717 de la cohorte) no tienen motivo registrado; además 16 534 estudios `WITHDRAWN`/`SUSPENDED` tienen `why_stopped` | Conteo de `why_stopped` por estado | Ninguna en la limpieza; los terminados sin motivo quedan fuera del Análisis 2 (`etiquetas.etiqueta_analisis2`) | Reduce la clase positiva del Análisis 2 |
| 10 | 2026-11-30 | Vocabulario de terminación en los textos de la cohorte: descripción detallada 3 108 estudios (21.9 % terminados frente a 11.6 % en la cohorte), criterios de elegibilidad 2 756, resumen breve 450, palabras clave 13. "terminated"/"terminate" tienen 46-49 % de terminados; "discontinued", "withdrawn" y "stopped" aparecen sobre todo en usos benignos (retiro de participantes, suspensión de fármacos) | `limpieza.cuantificar_vocabulario_terminacion` (`reportes/fuga_vocabulario_textos.csv`, `reportes/fuga_vocabulario_terminos.csv`) | Análisis 1 y 2: se conservan, como en la referencia. Análisis 3: se eliminan los términos con `limpieza.quitar_vocabulario_terminacion` | Posible sobreestimación de M0/M1 en los Análisis 1 y 2 por las representaciones de texto; se discute como limitación |
