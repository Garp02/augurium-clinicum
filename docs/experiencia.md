# Documento de experiencia del proyecto

Decisiones que modificaron el plan, su causa y su efecto sobre el cronograma (sección 3.6.4),
y riesgos del plan de contingencia que se activaron (sección 5).

| Fecha | Decisión o riesgo activado | Causa | Efecto en el cronograma | Responsable |
|---|---|---|---|---|
| 2026-11-29 | Se agrega `calculated_values` a las tablas extraídas | AACT ya calcula edades en años, número de sitios y conteos de desenlaces de forma homogénea; sirve para verificar las variables construidas | Ninguno | — |
| 2026-11-29 | País principal con respaldo en `countries` para estudios sin sitios | La regla "país con más sitios" no está definida sin sitios | Ninguno | — |
| 2026-11-29 | Anotaciones de la muestra de validación en `etiquetado/` (versionado) | Son datos creados por el equipo y no se pueden volver a descargar | Ninguno | — |
| 2026-11-30 | La categoría propia de faltantes (`MISSING`) se asigna en la capa plata y no al construir las variables | Así todas las variables categóricas usan la misma codificación; los faltantes numéricos se conservan | Ninguno | Ibrahim |
| 2026-11-30 | La selección de cohortes (`cohorte.py`) sigue leyendo la capa bronce | Las columnas que usa (estado, fechas, país, textos) no cambian con la limpieza; así se mantienen los conteos del hito 1 | Ninguno | Ibrahim |
| 2026-11-30 | Capa plata construida por Ibrahim (asignada a Omar en el día 3) | Bloqueaba la construcción de variables de la semana 2 | Recupera el retraso de la semana 1 | Ibrahim |
| 2026-11-30 | Se agregan indicadores de consistencia adicionales en plata (`edades_inconsistentes` y `primary_completion_inconsistente`) y modo de filtrado por oración en `quitar_vocabulario_terminacion` | Evitar rangos de edad negativos y reducir fuga contextual en PubMedBERT en el Análisis 3 | Ninguno | Alan Magno |
| 2026-11-30 | Módulo `oro.py` convierte booleanos nullable a categoría ternaria (`TRUE`/`FALSE`/`MISSING`) y separa estrictamente el conjunto libre de fuga (`COLUMNAS_FUGA_TEMPORAL`) para el Análisis 3 | Compatibilidad con scikit-learn (sin `pd.NA`), coherencia con capa plata y prevención de fuga por variables actualizadas post-registro (`enrollment`, `completion_date`, etc.) | Avanza la fase 3.3 (capa oro) | Alan Magno |
| 2026-11-30 | Módulos `exploracion.py` (cubo OLAP), `caracteristicas_m0.py` / `modelos_m0.py` (640 variables con TF-IDF + Doc2Vec ajustados por fold e inferencia invariante al lote) y `prediccion.py` (despliegue prospectivo con TreeSHAP nativo de XGBoost `pred_contribs=True`) | Cubrir exploración multidimensional (2.3), replicación completa de M0 (3.3/4) y evitar incompatibilidad `base_score="[5E-1]"` entre `xgboost 3.2` y `shap 0.48` en despliegue | Adelanta fases 2.3, 4, 5 y 6 sin bloqueo por datos crudos | Edgar Omar |
| 2026-11-30 | Se congela como corte canónico del proyecto la extracción AACT del `2026-11-30T19:28:50` (`74,994` estudios en replicación, `86,989` en temporal) y se regeneran `particiones_replicacion.parquet`, `conteos_cohorte_*.csv`, `comparacion_referencia.csv` y `fuga_vocabulario_*.csv` | Mantener 100 % de consistencia exacta entre `data/oro/`, los embeddings PubMedBERT compartidos en Drive y todos los reportes/particiones del repositorio (diferencia de +1 estudio `NCT01831115` frente al corte previo del 25-nov) | Ninguno (elimina discrepancias entre integrantes) | Alan Magno |
