# Auditoría metodológica de Augurium Clinicum

| Campo | Valor |
|---|---|
| Fecha | 2026-11-30, 20:30 CST; actualizada a las 22:45 CST (H01, H18 y sección 6) |
| Estado auditado | Rama `main`, commit `4fb7d46` (incluye `prediccion.py` y los cambios de `evaluacion.py` y `etiquetas.py`). El commit posterior `d7ba3e2` solo cambia `backlog.md` y no altera los hallazgos. Los commits `29772bc` y `6ad9c58` (Magno, posteriores) se revisaron de forma parcial: ver sección 7 |
| Auditor | Claude (Opus 5.5), a solicitud de Edgar Omar Cruz Gutiérrez |
| Destinatarios | Agente ejecutor (Antigravity) y equipo (Omar, Magno, Ibrahim) |
| Artículo de referencia | Elkin, M. E. y Zhu, X. (2021). *Predictive modeling of clinical trial terminations using feature engineering and embedding learning*. Scientific Reports, 11, 3446. https://doi.org/10.1038/s41598-021-82840-x |

Etiquetas de certeza usadas en este documento: **[Seguro]** (verificado en código, datos versionados o texto literal), **[Probable]** (inferencia fuerte), **[Especulando]** (hipótesis que hay que verificar).

---

## 0. Instrucciones para el agente ejecutor

Lee este documento completo antes de cambiar código. Estas reglas tienen prioridad sobre cualquier otra instrucción de este archivo.

1. **Punto de partida.** Commit `4fb7d46`. Si hay commits posteriores, revisa primero si ya resuelven algún hallazgo, para no repetir trabajo. No descartes cambios sin commit de otras personas.
2. **Orden.** Ejecuta por fases, en el orden de la sección 5. Una tarea (Hxx) por commit. Formato de mensaje del repositorio: `[main][<integrante>][add|update|fix] <descripción>`.
3. **Confirmación previa obligatoria del usuario** antes de:
   - hacer commit o push;
   - borrar, mover o sobrescribir archivos versionados, en especial `etiquetado/*.csv`, `reportes/particiones_*.parquet` y `reportes/*.csv`;
   - instalar paquetes;
   - descargas largas (AACT, API de ClinicalTrials.gov, modelos de Hugging Face);
   - corridas de cómputo de más de 30 minutos.
4. **Decisiones del equipo.** Los puntos marcados **DECISIÓN Dx** los decide el equipo. Detente y pregunta; no elijas por tu cuenta.
5. **Credenciales.** No leas, imprimas ni escribas credenciales. No toques `.env`.
6. **Aislamiento.** Toda transformación que aprende de los datos (`fit`) se ajusta solo con los datos de entrenamiento de la partición correspondiente.
7. **Números.** No escribas números a mano en documentos ni en el cuaderno: cada número sale de un archivo de `reportes/` generado por código.
8. **Referencia.** No modifiques `config.REF_*`.
9. **Pruebas.** Después de cada tarea, `pytest -q` en el entorno del proyecto debe pasar completo. Agrega las pruebas que pide el criterio de aceptación.
10. **Registro.** Anota cada decisión en `docs/experiencia.md` (fecha, decisión, causa, efecto, responsable) y cada hallazgo de datos en `docs/bitacora_calidad.md`. No borres renglones anteriores: una corrección va en un renglón nuevo que cita el renglón corregido.
11. **Líneas.** Los números de línea citados corresponden al estado auditado. Si no coinciden, ubica el elemento por su nombre (función, constante o archivo).
12. **Honestidad.** Si un criterio de aceptación no se cumple, no marques la tarea como terminada: reporta el resultado real.
13. **Servicios externos.** Respeta los bloqueos de acceso: si un servicio responde 403 o 429 de forma persistente, detente y repórtalo. No simules un navegador ni cambies de identidad para evadirlo.

### Glosario mínimo

- **Fuga de información:** el modelo recibe datos que no existirían al momento de predecir, o que contienen la respuesta.
- **Versión 0:** primera versión pública de un registro en ClinicalTrials.gov; representa la información disponible al registrar el protocolo.
- **Predicción fuera de muestra (OOF):** puntaje de un estudio calculado por un modelo que no lo vio al entrenar.
- **Calibración:** concordancia entre la probabilidad predicha y la frecuencia observada (si el modelo dice 0.20, cerca de 20 % de esos estudios debe terminar).
- **Lift al 20 %:** proporción de terminados entre el 20 % de mayor riesgo, dividida entre la proporción global.
- **Beneficio neto:** medida del análisis de curva de decisión que resta los falsos positivos ponderados por el costo relativo de revisar un protocolo viable.

---

## 1. Resumen ejecutivo

**Veredicto:** el proyecto no está listo para entrenar modelos. Hay 4 hallazgos críticos y 10 altos que invalidarían la comparación principal (M1 frente a M0) o impedirían reproducirla. Todos se pueden corregir antes de la primera corrida, porque todavía no existen resultados de modelos. [Seguro]

**Para el equipo:** la sección 6 reúne los puntos en que el trabajo de los integrantes no coincide, quién debe verificar cada uno y con qué comando.

Los cinco problemas que más pesan:

1. **Los integrantes tenían datos distintos.** En `4fb7d46`, la cohorte de replicación tenía 74,993 estudios en los reportes y en las particiones, y 74,994 en la capa oro; la temporal, 86,980 frente a 86,989 (H01). Después, `29772bc` (Magno) declaró oficial la instantánea de 74,994 y regeneró reportes y particiones: en GitHub ya coinciden, pero faltan las huellas SHA-256 y la ratificación del equipo (sección 7).
2. **M0 incluye `enrollment` y `enrollment_type`.** El artículo no los usa (suplemento, Tabla 1). El 90.8 % de la cohorte tiene inscripción real (`ACTUAL`), que se actualiza al cerrar el estudio: esto mete el desenlace en el modelo (H11).
3. **A2 y M1 reciben la duración real, la inscripción por sitio y la inscripción final** en los Análisis 1 y 2 (H12).
4. **Hay dos implementaciones de M0 incompatibles** (`modelos.py` y `modelos_m0.py`), y ninguna reproduce la especificación publicada de 40 + 500 + 100 variables con sus hiperparámetros finales (H13, H14).
5. **La muestra de validación del Análisis 2 no representa a la cohorte:** 29.5 % de sus estudios tiene identificadores asignados desde mediados de 2019 (NCT04 a NCT07) y 6.5 % menciona COVID-19 (H07). Magno ya anotó los 400 (`6ad9c58`); solo 93 pertenecen a la cohorte (sección 7).

### Fortalezas verificadas

- Arquitectura medallón con manifiestos y registro de conteos antes y después de cada paso.
- Particiones fijadas antes de modelar; prueba t corregida de Nadeau y Bengio, de la misma familia que la referencia.
- TF-IDF y Doc2Vec planeados dentro de cada partición: más estricto que la referencia, que calculó TF-IDF con los 68,999 estudios.
- Edades verificadas al 100 % contra `calculated_values`; distinción entre `NOT_APPLICABLE` y `MISSING`.
- Fuga léxica cuantificada y documentada (bitácora #10).
- Diseño de doble anotación ciega con arbitraje.
- Composición de la cohorte muy parecida a la referencia: 81.4 % intervencionales frente a 81.7 %, y 11.62 % terminados frente a 11.46 %.

### Información nueva que cambia el plan

- **El suplemento del artículo** especifica las 40 variables estadísticas, el TF-IDF, la configuración de Doc2Vec y los hiperparámetros finales. M0 puede replicarse con fidelidad (Anexo A). [Seguro]
- **Errata del artículo:** el texto dice 7,094 terminados, pero 61,095 + 7,904 = 68,999 y 7,904 / 68,999 = 11.46 %. Dos desgloses independientes del propio artículo también suman 7,904 (6,088 + 1,816 por patrocinador; 6,915 + 989 por tipo de estudio). La cifra correcta es 7,904. [Seguro]
- **ClinicalTrials.gov conserva todas las versiones de cada registro, pero hoy no hay una vía automática permitida para descargarlas.** El servicio interno que usa el paquete `cthist` respondió HTTP 403 (acceso prohibido) el 2026-11-30. El Análisis 3 se protege con un análisis de sensibilidad sin las variables que cambian después del registro (H18). [Seguro]
- **Los datos originales de la referencia** (68,999 identificadores NCT con variables) se publicaron, pero el enlace devuelve 404 (H41).

### Hallazgos por severidad

| ID | Sev. | Título | Decisión | Responsable sugerido |
|---|---|---|---|---|
| H01 | Crítica | Datos no congelados entre integrantes | D1 | Ibrahim |
| H11 | Crítica | `enrollment` y `enrollment_type` en M0 | — | Omar |
| H12 | Crítica | Fuga en A2/M1 por selección "todas las columnas menos…" | — | Magno |
| H14 | Crítica | Dos implementaciones paralelas de M0 y de la escalera | D4 | Omar + Magno |
| H04 | Alta | Criterios de cohorte distintos de la referencia | D2 | Ibrahim |
| H07 | Alta | Muestra de validación fuera de la cohorte | D3 | Omar |
| H08 | Alta | Falta el manual de anotación | — | Omar |
| H13 | Alta | M0 no reproduce la especificación publicada | — | Omar |
| H18 | Alta | Análisis 3 usa la versión actual de campos que cambian | D5 | Magno |
| H21 | Alta | Hipótesis principal ambigua y comparaciones múltiples | D9 | Omar |
| H25 | Alta | Falta un control negativo con etiquetas permutadas | — | Omar |
| H29 | Alta | Análisis 3 sin comparación pareada M1 frente a M0 | — | Magno |
| H30 | Alta | Probabilidades no calibradas | — | Omar |
| H38 | Alta | El modelo desplegado no es el evaluado | — | Omar |
| H02 | Media | Base de datos analítica local y consultas SQL | — | Ibrahim |
| H03 | Media | Reproducibilidad del entorno y de los modelos de texto | — | Ibrahim |
| H06 | Media | Población del Análisis 3 y estados no finales | — | Magno |
| H09 | Media | Incertidumbre de la validación y segundo etiquetador | — | Omar |
| H10 | Media | Estimando del Análisis 2 | — | Omar |
| H15 | Media | Truncamiento de PubMedBERT y versión no fijada | — | Magno |
| H16 | Media | Fuga léxica en Análisis 1–2 y fuga residual en Análisis 3 | — | Magno |
| H17 | Media | Longitudes calculadas antes del filtrado de texto | — | Magno |
| H19 | Media | Variables nuevas con ganancia esperada | — | Magno + Ibrahim |
| H20 | Media | Ajuste de hiperparámetros | D6 | Magno |
| H22 | Media | Umbrales distintos entre modelos; matrices de confusión | — | Omar |
| H23 | Media | Criterio de replicación de M0 y prueba contra una constante | — | Omar |
| H26 | Media | Casi duplicados entre particiones | D7 | Ibrahim |
| H28 | Media | Caché por partición, predicciones fuera de muestra y nombres de archivos | — | Magno |
| H31 | Media | Criterio de éxito del negocio impreciso | D8 | Omar |
| H32 | Media | Utilidad clínica con curva de decisión | — | Omar |
| H33 | Media | Desempeño por subgrupos | — | Magno |
| H35 | Media | Plan de SHAP | — | Magno |
| H36 | Media | Triangulación de la importancia de variables | — | Magno |
| H39 | Media | Correcciones al registro | — | Ibrahim |
| H40 | Media | Listas de verificación de reporte | — | Ibrahim |
| H05 | Baja | Lista de países de la cohorte temporal | — | Ibrahim |
| H24 | Baja | A0 → A1 cambia dos cosas a la vez | — | Magno |
| H27 | Baja | Dependencia por patrocinador | — | Magno |
| H34 | Baja | Empates en `lift_superior` | — | Omar |
| H37 | Baja | Cubo OLAP: nombre de medida y variables consecuencia | — | Omar |
| H41 | Baja | Datos originales de la referencia | — | Omar |

### Decisiones que debe tomar el equipo

| ID | Pregunta | Opción recomendada | Hallazgo |
|---|---|---|---|
| D1 | ¿Qué instantánea de AACT es la oficial? | Ratificar la que eligió Magno en `29772bc` (extracción del 2026-11-30T19:28:50; 74,994 / 86,989), porque ya generó los reportes, las particiones y los embeddings; registrar sus huellas SHA-256 | H01 |
| D2 | ¿Qué variante de cohorte se usa? | Países calculados sobre el registro completo + estudios registrados antes del 2019-06-01, si queda más cerca de 68,999 | H04 |
| D3 | ¿Cómo se valida la etiqueta del Análisis 2 dentro de la cohorte? | Conservar las 93 anotaciones de Magno que pertenecen a la cohorte, agregar 307 estudios nuevos de la cohorte (Magno los anota) e Ibrahim anota esos 400 | H07 |
| D4 | ¿Qué implementación de M0 sobrevive? | `caracteristicas_m0.py` + `modelos_m0.py` como base; `modelos.py` se reescribe encima | H14 |
| D5 | ¿Cómo se acota en el Análisis 3 la fuga por campos que cambian después del registro? | Análisis de sensibilidad sin esos campos + declarar la limitación; opcional, revisión manual de 30 registros en el sitio de ClinicalTrials.gov | H18 |
| D6 | ¿Cómo se ajustan los hiperparámetros de A1–A3? | Conjunto de ajuste estratificado de 10 %, excluido de las 25 particiones | H20 |
| D7 | ¿Particiones por grupos de duplicados? | Sí, solo si 1 % o más de los estudios pertenece a un grupo de casi duplicados | H26 |
| D8 | ¿El lift ≥ 2.0 se exige a la estimación o al límite inferior del IC? | Éxito = estimación puntual ≥ 2.0; "éxito robusto" si además el límite inferior del IC al 95 % ≥ 2.0 | H31 |
| D9 | ¿Cuál es la hipótesis principal? | A3 (M1) supera a A0 (ensamble XGBoost de M0) en AUC-ROC, Análisis 1 | H21 |

---

## 2. Alcance y método de la auditoría

**Revisado:** todo `src/augurium/`, todas las pruebas, el cuaderno, `docs/`, `reportes/`, `etiquetado/`, el historial de commits, el texto completo del artículo (Europe PMC, PMC7876037), su suplemento (Springer, MOESM1) y el repositorio público de los autores.

**No revisado o no ejecutado:**

- La propuesta original del proyecto: no está en el repositorio.
- Ningún cálculo sobre datos: en la copia auditada `data/bronze/` está vacío.
- Pruebas: en el entorno base de esta máquina pasaron 24 de 25 de `test_evaluacion.py` y `test_etiquetas_cohorte.py`. La que falla (`test_flujo_arbitraje_ciego_y_particiones_a2`) necesita `pyarrow`, ausente en ese entorno; no es un defecto del código. Las demás pruebas no se ejecutaron porque faltan `pyarrow`, `gensim`, `xgboost`, `imbalanced-learn`, `shap` y `torch`.

**Advertencia:** el repositorio cambió durante la auditoría. Entre las 19:34 y las 20:22 aparecieron cuatro commits (`b981557`, `9983631`, `4578a7a` y `4fb7d46`). Este documento cubre el estado del commit `4fb7d46`. Después llegó `d7ba3e2`, que solo cambia `backlog.md`.

---

## 3. Hallazgos detallados

### A. Datos, base de datos y reproducibilidad

#### H01 — Crítica — Datos no congelados entre integrantes

**Evidencia** [Seguro]:

| Archivo | Autor y fecha | Replicación | Temporal |
|---|---|---|---|
| `reportes/conteos_cohorte_replicacion.csv`, `conteos_cohorte_temporal.csv` | Ibrahim, 2026-11-29 22:59 | 74,993 (8,717 terminados) | 86,980 (10,227 positivos) |
| `reportes/particiones_replicacion.parquet` | Ibrahim, 2026-11-29 22:59 | 74,993 `nct_id` | — |
| `reportes/conteos_oro_replicacion.csv`, `conteos_oro_temporal.csv` | Magno, 2026-11-30 20:06 | 74,994 (8,717 terminados) | 86,989 (10,227 positivos) |
| `docs/bitacora_calidad.md` #13 | Magno | cita 74,994 | — |

**Estudio que difiere** (verificado el 2026-11-30): `NCT01831115` está en la capa oro de Magno y no en las particiones. Es observacional, de Suiza y completado, con inicio el 2006-04-30 y término el 2016-12-31. Su registro se actualizó en ClinicalTrials.gov el 2026-11-26 y el cambio se publicó el 2026-11-30, después de la fecha de los datos de la extracción de Ibrahim (AACT actualizada al 2026-11-25). [Seguro sobre las fechas; Probable sobre la causa]

**Problema:** las capas plata y oro de Magno se construyeron con otra extracción de AACT, que se actualiza a diario. [Probable]

**Consecuencias** [Seguro]:

- `modelos_m0._alinear_con_particiones` (`modelos_m0.py:316–318`) lanza `ValueError` con la tabla oro de Magno.
- `modelos.evaluar_cv_repetida` (`modelos.py:342`) usa `.loc[particiones["nct_id"]]` y descarta en silencio el estudio sobrante: las dos implementaciones evaluarían conjuntos distintos.
- `etiquetas.ejecutar_flujo_arbitraje` (`etiquetas.py:200–214`) crearía `particiones_analisis2.parquet` desde la tabla oro de 74,994.
- Nadie fuera del equipo podría reproducir los números del artículo.

**Cambio requerido:**

1. **DECISIÓN D1:** ratificar la instantánea oficial (Magno ya eligió una en `29772bc`; sección 7).
2. En `extraccion.py`, calcular el SHA-256 de cada Parquet y guardarlo en `manifiesto.json` (clave `sha256` por tabla). Agregar `verificar_instantanea()`, que compara los hashes y aborta si difieren, y una opción de línea de comandos `--verificar`.
3. Versionar una copia del manifiesto sin datos en `reportes/manifiesto_bronce.json`.
4. Acción humana: compartir los Parquet oficiales en la carpeta del equipo.
5. Reconstruir plata y oro desde la instantánea oficial; regenerar `conteos_oro_*.csv`.
6. Agregar a `modelos.evaluar_cv_repetida` la misma verificación de identificadores que `_alinear_con_particiones`.
7. Llamar a `verificar_instantanea()` al inicio de `limpieza`, `oro` y de los módulos de modelado.
8. No relajar la verificación de `_alinear_con_particiones` para que el código corra: descartar estudios en silencio oculta este hallazgo en vez de resolverlo.

**Alternativa citable:** AACT publica copias mensuales permanentes (volcado de PostgreSQL o archivos planos de unos 2.3 GB comprimidos cada uno; requiere cuenta). Usar una de ellas permite que cualquiera reproduzca los datos. [Probable]

**Criterio de aceptación:**

- `python -m augurium.extraccion --verificar` termina sin error en las tres computadoras.
- Prueba nueva `test_evaluar_cv_repetida_rechaza_ids_distintos`.
- El número de renglones de `conteos_oro_replicacion.csv` es igual al de `particiones_replicacion.parquet`.

#### H02 — Media — Base de datos analítica local y consultas SQL versionadas

**Problema:** no existe una capa de consultas. El equipo pidió montar una base de datos con el esquema de AACT y las consultas para obtener la información.

**Recomendación:** DuckDB, una base de datos analítica en un solo archivo, sin servidor.

- Lee directamente los Parquet de la capa bronce: no duplica los datos en disco.
- Su dialecto SQL es casi idéntico al de PostgreSQL, el motor de AACT: las consultas de la documentación de AACT funcionan con cambios mínimos.
- Tiene `GROUP BY CUBE` y `ROLLUP`, las operaciones estándar de un cubo OLAP.

**Alternativa:** PostgreSQL local restaurando una copia de AACT con `pg_restore`. Solo conviene si se necesitan tablas fuera de las 16 actuales. El volcado comprimido pesa unos 2.3 GB y la base restaurada ocupa varias veces más [Probable]; en una máquina con 15 GB libres es arriesgado.

**Cambio requerido:**

1. Agregar `duckdb==2.0.1` a `requirements.txt`. Es la versión publicada en PyPI al 2026-11-30; requiere confirmación para instalar.
2. Crear `src/augurium/basedatos.py` con `conectar()`, `crear_esquemas()` y `ejecutar_sql(nombre, **parametros)` (Anexo B.1). La base vive en `data/aact.duckdb`, que `.gitignore` ya excluye.
3. Esquemas: `ctgov` (vistas sobre `data/bronze/`, con los mismos nombres de tabla y columna que AACT), `plata` (vistas sobre `data/plata/`) y `oro` (vistas sobre `data/oro/`).
4. Crear la carpeta versionada `sql/` con las consultas del Anexo B: cohorte con trazabilidad por paso, calidad de datos, duplicados, área terapéutica, historial del patrocinador y cubo OLAP.
5. **Verificación por doble implementación:** la cohorte calculada en SQL debe coincidir con la de `cohorte.py`. Si dos implementaciones independientes dan el mismo resultado, un error en una de ellas se vuelve visible.

**Criterio de aceptación:**

- `tests/test_basedatos.py::test_cohorte_sql_igual_a_pandas` con Parquet sintéticos en `tmp_path`.
- Con los datos reales, `sql/10_cohorte_replicacion.sql` produce exactamente los mismos `nct_id` que `cohorte.seleccionar_cohorte_replicacion`. Si difieren solo por empates en el lugar 25 de países, se documenta.
- `sql/60_calidad.sql` reproduce los conteos de la bitácora: #5 (73 fechas inconsistentes) y #9 (3,555 terminados sin motivo).

#### H03 — Media — Reproducibilidad del entorno y de los modelos de texto

**Evidencia:**

- `texto.py:110` carga `NeuML/pubmedbert-base-embeddings` sin fijar la revisión del modelo.
- No hay un archivo de bloqueo de versiones con todas las dependencias transitivas.
- Doc2Vec usa `workers=1` (determinista pero lento). Con varios hilos, gensim deja de ser determinista.

**Cambio requerido:**

1. Generar `requirements-lock.txt` con `pip freeze` desde el entorno que corre las pruebas completas.
2. Fijar `revision=<hash del commit del modelo>` en `SentenceTransformer` y guardar ese hash en `config.py`.
3. Guardar en cada corrida `reportes/entorno_<analisis>.json`: versiones de Python y paquetes, semillas, hash de la instantánea y fecha.
4. Si Doc2Vec usa varios hilos para ahorrar tiempo, documentarlo como fuente de variación no determinista.

**Criterio de aceptación:** `reportes/entorno_analisis1.json` existe y contiene las versiones y el hash de la instantánea.

### B. Cohortes

#### H04 — Alta — Criterios de cohorte distintos de la referencia

**Evidencia** [Seguro]:

- **Países.** El artículo define los 25 países como los que tienen al menos 1,000 estudios entre los 311,260 descargados, antes de filtrar. `cohorte._filtro_paises` (`cohorte.py:68`) los calcula sobre la cohorte ya filtrada por estado y fechas.
- **Fecha de registro.** El artículo usó los registros existentes en mayo de 2019. El código no filtra `study_first_submitted_date`, así que incluye estudios registrados después de esa fecha con término previo al 2019-06-01 (registro retrospectivo). Ningún registro posterior a mayo de 2019 podía estar en los datos de la referencia.
- **Criterio 3.** El criterio "término anterior al 2019-06-01" no aparece en el artículo. Es una aproximación razonable al estado de los registros en mayo de 2019 y debe describirse como tal.

**Por qué importa:** la cohorte tiene 8.7 % más estudios que la referencia (74,993 frente a 68,999). Parte de la diferencia puede venir de estos dos puntos. [Probable]

**Cambio requerido:**

1. Agregar a `seleccionar_cohorte_replicacion` los parámetros `base_paises` (`"cohorte"` o `"registro"`) y `fecha_registro_max` (`None` o una fecha).
2. Con `base_paises="registro"`, calcular el país principal de todos los estudios registrados antes de `fecha_registro_max` (con cualquier estado) y tomar los 25 países con más estudios.
3. Generar `reportes/sensibilidad_cohorte.csv` con las 4 combinaciones: tamaño, % terminados, % intervencionales y lista de países.
4. **DECISIÓN D2**, con una regla fijada antes de ver resultados: elegir la variante con el tamaño más cercano a 68,999 entre las que cumplen |Δ % terminados| < 1.5 puntos.
5. Si cambia la cohorte, se regeneran las particiones (ver H20 y H26: hacerlo una sola vez).

**Criterio de aceptación:**

- Pruebas sintéticas `test_filtro_fecha_registro` y `test_paises_base_registro`.
- `reportes/sensibilidad_cohorte.csv` versionado y citado en el cuaderno.

#### H05 — Baja — La cohorte temporal elige países con datos del periodo de prueba

**Evidencia:** `seleccionar_cohorte_temporal` reutiliza `_filtro_paises`, que cuenta estudios de 2000–2017, incluido el periodo de prueba 2013–2017.

**Cambio requerido:** calcular la lista con estudios de 2000–2012, o reutilizar la lista de la cohorte de replicación. Documentar la elección.

#### H06 — Media — Población del Análisis 3 y estados no finales

**Evidencia:** en todo AACT hay 25,652 estudios con inicio en 2013–2017 sin estado final (`info_tem` del cuaderno). Quedan fuera de la prueba temporal.

**Problema:** la población evaluada es "estudios que llegaron a `COMPLETED` o `TERMINATED`". Los estudios largos o sin actualizar (`UNKNOWN`) quedan subrepresentados en la prueba.

**Aclaración sobre el diseño temporal:** dividir por año de inicio y usar desenlaces conocidos hoy para los estudios de entrenamiento es una validación temporal estándar. No es fuga, porque no usa etiquetas del conjunto de prueba. Lo incorrecto sería llamarlo "simulación prospectiva en 2013". [Seguro]

**Cambio requerido:**

1. Reportar por año de inicio el número de estudios excluidos por estado no final, desglosado por estado, después de aplicar los filtros de país y textos.
2. Describir la población objetivo en el artículo con esas cifras.
3. Opcional: análisis de sensibilidad con `WITHDRAWN` como positivo. Kavalci y Hartshorn (2023) agruparon terminados y retirados como fracaso.

**Criterio de aceptación:** existe `reportes/excluidos_no_finales_por_anio.csv` y el cuaderno lo cita.

### C. Etiquetas del Análisis 2

#### H07 — Alta — La muestra de validación está fuera de la cohorte

**Evidencia** [Seguro]:

- `etiquetas.extraer_muestra_validacion` (`etiquetas.py:65`) muestrea entre todos los terminados de AACT.
- En `etiquetado/muestra.csv`: 118 de 400 estudios (29.5 %) tienen identificador NCT04 a NCT07, asignados aproximadamente desde mediados de 2019. Esos estudios casi con seguridad no pueden pertenecer a una cohorte con término anterior al 2019-06-01.
- 26 de 400 motivos (6.5 %) mencionan COVID-19 o la pandemia.
- En `4fb7d46`, `muestra_magno.csv` y `muestra_ibrahim.csv` tenían 0 anotaciones. En `6ad9c58`, Magno anotó los 400 (160 positivos); solo 93 de esos estudios pertenecen a la cohorte de replicación de 74,994. Ibrahim tiene 0 anotaciones.

**Por qué importa:** la precisión y la sensibilidad de las reglas se estimarían en otra población, con motivos que no existen en la cohorte.

**Cambio requerido** (actualizado tras `6ad9c58`, para conservar el trabajo de Magno):

1. **DECISIÓN D3**, antes de que Ibrahim anote.
2. Agregar a `extraer_muestra_validacion` un parámetro `universo` (`pd.Series` de `nct_id`) para muestrear solo los terminados con motivo de la cohorte de replicación oficial: 8,717 − 1,057 = 7,660 estudios. [Probable para el corte de 74,994, que tiene los mismos 8,717 terminados]
3. Conservar las 93 anotaciones de Magno que pertenecen a la cohorte y muestrear 307 estudios nuevos de la cohorte, con `excluir` = esos 93, para llegar a 400 dentro de la cohorte.
4. Plantillas ciegas: Magno anota los 307 nuevos; Ibrahim anota los 400 (93 + 307) sin ver las anotaciones de Magno.
5. No borrar las 307 anotaciones de Magno fuera de la cohorte: se reportan aparte como validación en otra población.
6. Con confirmación del usuario, reorganizar los archivos de `etiquetado/` sin borrar ninguno.

**Criterio de aceptación:** prueba `test_muestra_validacion_dentro_de_cohorte`: todos los `nct_id` muestreados pertenecen al universo.

#### H08 — Alta — Falta el manual de anotación

**Problema:** sin una definición escrita, dos anotadores interpretan distinto los casos dudosos y el kappa baja de 0.80 por desacuerdo de criterio, no de lectura.

**Cambio requerido:** crear `etiquetado/manual_anotacion.md` antes de anotar, con:

1. Definición de "bajo reclutamiento": reclutamiento, inscripción o acumulación insuficiente o lenta; falta de pacientes elegibles; baja participación.
2. Regla para motivos mixtos: si el bajo reclutamiento aparece entre los motivos, vale 1.
3. Casos que valen 0 si no mencionan reclutamiento: financiamiento, decisión del patrocinador, seguridad, eficacia, salida del investigador, suministro del fármaco.
4. Motivo sin información ("Study closed", "Sponsor decision"): vale 0.
5. Diez ejemplos positivos, diez negativos y cinco dudosos resueltos.
6. Piloto con 20 casos fuera de la muestra; ajustar el manual antes de empezar.
7. Magno ya anotó sin manual (`6ad9c58`): que escriba los criterios que usó; el manual parte de ellos y se aplica a las anotaciones nuevas.

**Criterio de aceptación:** el manual existe, está versionado y el cuaderno lo cita.

#### H09 — Media — Incertidumbre de la validación y segundo etiquetador

**Problema:** los umbrales (κ ≥ 0.80, precisión ≥ 0.90, sensibilidad ≥ 0.85) se aplican a estimaciones puntuales sin intervalo. Con unas 175 positivas en 400, la sensibilidad tiene un margen de ± 5 puntos aproximadamente. [Probable]

**Cambio requerido:**

1. Reportar intervalos de Wilson al 95 % para precisión y sensibilidad: `scipy.stats.binomtest(k, n).proportion_ci(method="wilson")`.
2. Opcional (herramienta de aprendizaje por transferencia): comparar las reglas con el clasificador público `opentargets/clinical_trial_stop_reasons`. Es un BERT con 17 categorías, entre ellas `Insufficient_Enrollment`, entrenado con 3,747 motivos curados a mano (Razuvayevskaya et al., 2024). Sirve como segundo etiquetador automático y como validación externa. [Probable]

**Criterio de aceptación:** `reportes/validacion_etiquetas_a2.csv` incluye los intervalos de confianza.

#### H10 — Media — Estimando del Análisis 2

**Evidencia:** `etiqueta_analisis2` excluye 4,258 terminados por otros motivos y 1,057 sin motivo.

**Problema:** la pregunta respondida es "terminado por bajo reclutamiento frente a completado", que es más fácil que distinguirlo de todos los demás estudios, porque quita los negativos difíciles. Es una elección válida si se declara. [Seguro]

**Cambio requerido:**

1. Escribir el estimando exacto en `docs/diseno_prueba.md`.
2. Agregar un análisis de sensibilidad uno contra todos: negativos = completados + terminados por otro motivo.
3. En el cubo OLAP, marcar la tasa de bajo reclutamiento como preliminar mientras las reglas no estén validadas (`exploracion.py:214`).

### D. Variables y fuga de información

#### H11 — Crítica — `enrollment` y `enrollment_type` en M0

**Evidencia** [Seguro]:

- `caracteristicas_m0.py:45` incluye `"enrollment"` en `COLUMNAS_NUMERICAS_M0`, y `caracteristicas_m0.py:79` incluye `"enrollment_type"` en `COLUMNAS_CATEGORICAS_M0`.
- `modelos.py:57–58` incluye ambas en `COLUMNAS_BASE_M0`.
- `modelos_m0.py:346` usa `PreprocesadorM0(libre_de_fuga=False)` en los Análisis 1 y 2.
- La bitácora #13 decide "se conservan para replicar M0".
- Las 40 variables estadísticas de la referencia (suplemento, Tabla 1, columna izquierda; Anexo A) **no incluyen** inscripción, tipo de inscripción, fechas ni duraciones.

**Por qué importa:** la bitácora #13 muestra que el 90.8 % de la cohorte (68,095 de 74,994) tiene `enrollment_type = ACTUAL`, el valor final cargado al cerrar el estudio. Un estudio terminado antes de tiempo tiene menos participantes reales. Con esas variables, M0 deja de ser una réplica y su AUC queda inflada.

**Cambio requerido:**

1. Quitar `enrollment` y `enrollment_type` de M0. Se resuelve al implementar el bloque de 40 variables de H13.
2. Agregar en la bitácora un renglón nuevo que corrija la decisión de #13 y la cite: "La referencia no usa inscripción (suplemento, Tabla 1)".

**Criterio de aceptación:** prueba `test_m0_no_usa_variables_prohibidas`: ningún nombre de `PreprocesadorM0().fit(...).get_feature_names_out()` proviene de `config.VARIABLES_PROHIBIDAS` (H12).

#### H12 — Crítica — Fuga en A2/M1 por selección "todas las columnas menos…"

**Evidencia** [Seguro]:

- `modelos.columnas_tabulares(df, "m1")` (`modelos.py:142–149`) toma todas las columnas de oro excepto `COLUMNAS_NO_PREDICTORAS` (`modelos.py:40`), que solo excluye identificadores, fechas y `why_stopped`.
- Por eso A2 y A3 reciben, en los Análisis 1 y 2:
  - `enrollment` y `enrollment_type`;
  - `duracion_planeada_dias`, calculada con la fecha real de término (`oro.py:444`);
  - `enrollment_por_sitio` (`oro.py:460`);
  - `fechas_inconsistentes`.
- `caracteristicas_m0.COLUMNAS_ADICIONALES_M1` también incluye `duracion_planeada_dias` (línea 116) y `enrollment_por_sitio` (línea 120).
- La lista `config.COLUMNAS_FUGA_TEMPORAL` (`config.py:131`) ya contiene todas estas columnas. El error es aplicarla solo al Análisis 3.

**Por qué importa:** en un estudio terminado, la "duración planeada" medida con fechas reales es la duración real, que es corta justamente porque terminó. Un resultado de "M1 supera a M0" saldría de la fuga y no del método.

**Cambio requerido:**

1. En `config.py`, crear `VARIABLES_PROHIBIDAS` = `COLUMNAS_FUGA_TEMPORAL` + `overall_status`, `terminado` y `bajo_reclutamiento`, y aplicarla en **todos** los análisis.
2. Crear listas de variables permitidas: `VARIABLES_M0` (las 40 del Anexo A) y `VARIABLES_ADICIONALES_A2` (lista explícita; ver la tabla de niveles y H19).
3. Una sola función `seleccionar_variables(df, conjunto)` usada por todos los módulos. Ningún modelo selecciona "todas menos…".
4. Comprobación al ajustar: si una variable prohibida llega a la matriz, el programa lanza un error.

**Niveles de las variables:**

| Variable o grupo | Nivel | Análisis 1–2 | Análisis 3 y despliegue |
|---|---|---|---|
| `why_stopped`, `overall_status`, campos de resultados, `last_known_status`, `facility_status` | Prohibida | No | No |
| `enrollment` y `enrollment_type` (valor final) | Prohibida | No | Solo el valor planeado de la versión 0 |
| `completion_date`, `primary_completion_date` y sus tipos | Prohibida | No | Solo la fecha prevista de la versión 0 |
| `duracion_planeada_dias`, `enrollment_por_sitio`, `fechas_inconsistentes`, `primary_completion_inconsistente` | Prohibida (derivadas de valores finales) | No | Solo recalculadas desde la versión 0 |
| Número de sitios, países y brazos; textos de criterios, descripción, resumen y palabras clave | Cambiante | Sí, como en la referencia | Versión 0, o evidencia de la auditoría de H18 |
| `anio_inicio`, `mes_inicio`, `retraso_registro_dias` (usan la fecha real de inicio) | Cambiante | Sí, documentado | Desde la fecha prevista de la versión 0 |
| Fase, tipo de estudio, asignación, enmascaramiento, sexo, edades, voluntarios sanos, clase del patrocinador, parte responsable, comité de monitoreo, regulación de la FDA | Estable [Probable] | Sí | Sí |

Nota: hoy no hay una vía automática permitida para obtener la versión 0 (H18). Mientras no la haya, en el Análisis 3 no se usan las variables prohibidas y las cambiantes se evalúan con el análisis de sensibilidad de H18.

**Criterio de aceptación:**

- Prueba `test_ninguna_variable_prohibida_en_ningun_modelo`, parametrizada por análisis y por modelo (M0, A0–A3).
- El control negativo de H25 pasa.

#### H13 — Alta — M0 no reproduce la especificación publicada

**Evidencia:** comparación entre `caracteristicas_m0.py` / `modelos_m0.py` y el artículo con su suplemento.

| Elemento | Implementación actual | Referencia (artículo y suplemento) [Seguro] |
|---|---|---|
| Variables estructuradas | Unas 28 numéricas + 33 categóricas codificadas en one-hot, incluidos 25 países e `enrollment` | 40 variables nombradas (Anexo A): 12 de texto de elegibilidad, indicador de país principal EE. UU., y otras |
| TF-IDF | Palabras clave + resumen breve; tamaño variable = 640 − estructuradas − 200 (`caracteristicas_m0.py:286`) | Solo el campo de palabras clave; 500 términos; palabras vacías de NLTK; `TfidfVectorizer` de scikit-learn con normalización L2 |
| Doc2Vec | 200 dimensiones; descripción + criterios; 10 épocas; `min_count=2`; tasa de aprendizaje por omisión | 100 dimensiones; solo la descripción detallada; PV-DM; tasa de aprendizaje α = 0.05; 100 épocas; `min_count=5`; `negative=5`; entrenado en cada partición e inferido para entrenamiento y prueba |
| XGBoost | Búsqueda aleatoria de 20 configuraciones | 300 árboles, γ = 5, profundidad máxima 4, peso mínimo por hijo 5, submuestreo 1, muestreo de columnas 0.6; tasa de aprendizaje no reportada (usar la de XGBoost por omisión, 0.3) [Probable] |
| Bosque aleatorio | Búsqueda aleatoria | 1,000 árboles, Gini, √m variables por división, mínimo 2 para dividir, mínimo 4 por hoja, sin bootstrap |
| Red neuronal | Búsqueda aleatoria | 1 capa oculta de 100 nodos, activación sigmoide, Adam, lote de 80, 10 épocas |
| Regresión logística | Búsqueda aleatoria | Penalización L2, solucionador liblinear (cita a Yu, Huang y Lin); C no reportado (usar 1.0) [Probable] |
| Ensamble | 10 submuestras 1:1, promedio de probabilidades | Igual: 10 submuestras 1:1, promedio de probabilidades, umbral 0.5 |
| Normalización | Estandarización de numéricas | No usada ("no mejoró el desempeño") |

**Cambio requerido:**

1. Reescribir el bloque estructurado de `PreprocesadorM0` para producir exactamente las 40 variables del Anexo A.
2. TF-IDF: `TfidfVectorizer(max_features=500, stop_words=<lista de NLTK>)` solo sobre `texto_palabras_clave`, ajustado en la partición de entrenamiento. Total: 40 + 500 + 100 = 640.
3. Doc2Vec con los parámetros de la referencia.
4. M0 usa los **hiperparámetros publicados**, sin búsqueda. Esto también elimina la fuga por ajuste en M0 (H20).
5. Sensibilidad opcional "M0 reajustado" con el mismo presupuesto que M1, para responder a la objeción de que M1 gana solo porque se ajustó con estos datos.
6. La estandarización se puede mantener para la red y la regresión logística, documentada como desviación.

**Costo:** Doc2Vec con 100 épocas puede tardar horas por partición. Hay que medirlo primero en una partición y guardar en caché las variables (H28). [Especulando sobre la duración]

**Criterio de aceptación:**

- `test_m0_tiene_40_estadisticas_500_tfidf_100_doc2vec`.
- `test_tfidf_solo_palabras_clave`.
- `test_doc2vec_parametros_referencia`, que lee `vector_size`, `epochs`, `min_count`, `negative`, `alpha` y `dm` del modelo ajustado.

#### H14 — Crítica — Dos implementaciones paralelas de M0 y de la escalera

**Evidencia** [Seguro]:

- `modelos.py` (Magno): M0 con `EnsambleSubmuestreo` y solo las variables tabulares de `COLUMNAS_BASE_M0`, sin TF-IDF ni Doc2Vec; usa los hiperparámetros por omisión de `_crear_xgboost`.
- `modelos_m0.py` + `caracteristicas_m0.py` (Omar): M0 con TF-IDF y Doc2Vec, más búsqueda de hiperparámetros.
- En `4fb7d46`, `modelos.buscar_hiperparametros` (`modelos.py:233`) no se llamaba desde ningún lugar del código: A1–A3 correrían sin ajuste, mientras M0 sí se ajusta. Eso rompe la regla de "mismo presupuesto para todos los modelos". Desde `6ad9c58` la llama `experimentos.py` (sección 7).
- `modelos.py` no guarda predicciones fuera de muestra.
- El cuaderno lee `resultados_analisis{1,2,3}.csv`, pero `modelos_m0.py` escribe `resultados_m0_analisis{1,2,3}.csv`.

**Por qué importa:** A0 sería distinto según el módulo, y la escalera A0 → A3 no compararía lo que dice comparar.

**Cambio requerido** (**DECISIÓN D4**):

1. Un solo constructor de variables base: `caracteristicas_m0.PreprocesadorM0`, corregido según H13.
2. Una sola escalera:
   - **A0:** `EnsambleSubmuestreoM0` con XGBoost sobre las 640 variables.
   - **A1:** XGBoost individual con `scale_pos_weight` sobre las mismas 640 variables.
   - **A2:** A1 + `VARIABLES_ADICIONALES_A2`.
   - **A3:** A2 + PubMedBERT reducido con PCA a 100 componentes.
3. Eliminar `modelos.EnsambleSubmuestreo`, `modelos.COLUMNAS_BASE_M0` y `modelos.fabrica_modelos_m0`, con confirmación.
4. Un punto de entrada, `python -m augurium.experimentos --analisis N`, que escribe:
   - `reportes/resultados_analisisN.csv`: métricas de todos los modelos por partición;
   - `reportes/predicciones_analisisN.parquet`: predicciones fuera de muestra con `nct_id`, repetición, partición, modelo y puntaje.

**Criterio de aceptación:**

- Una sola definición de A0 en el código, verificada con `grep`.
- Las celdas del cuaderno leen los archivos que escriben los módulos.
- `test_escalera_usa_mismas_variables_base` comprueba que A0 y A1 reciben la misma matriz.

#### H15 — Media — Truncamiento de PubMedBERT y versión no fijada

**Evidencia:** `texto.COLUMNAS_TEXTO_DEFECTO` concatena título, resumen, descripción, palabras clave y criterios en un solo texto. El modelo `NeuML/pubmedbert-base-embeddings` trunca la entrada a 512 subpalabras (tarjeta del modelo) [Seguro]. Los criterios y las palabras clave, al final del texto, casi nunca llegan al modelo. [Probable]

**Cambio requerido:**

1. Calcular representaciones por campo: (a) título + resumen breve; (b) descripción detallada dividida en fragmentos de unas 300 palabras, promediados; (c) criterios.
2. Reportar el porcentaje de textos truncados por campo.
3. Fijar la revisión del modelo (H03).
4. Ajustar el PCA a 100 componentes por bloque, dentro de cada partición.

**Criterio de aceptación:** `reportes/truncamiento_pubmedbert.csv` existe; las pruebas verifican que el PCA se ajusta solo con entrenamiento.

#### H16 — Media — Fuga léxica en Análisis 1–2 y fuga residual en Análisis 3

**Evidencia:** 3,108 descripciones de la cohorte contienen vocabulario de terminación; entre ellas, 21.9 % son terminados, frente a 11.6 % en toda la cohorte (bitácora #10). Doc2Vec (M0) y PubMedBERT (M1) pueden aprovecharlo en distinta medida.

**Cambio requerido:**

1. Sensibilidad en el Análisis 1: repetir A0 y A3 con textos filtrados (`quitar_vocabulario_terminacion(quitar_oracion=True)`) y reportar ambas comparaciones.
2. **Detector de fuga residual**, para el Análisis 3:
   - entrenar TF-IDF de 1 a 3 palabras + regresión logística sobre las descripciones ya filtradas del entrenamiento temporal;
   - listar los 50 n-gramas con mayor coeficiente positivo;
   - revisarlos a mano en busca de lenguaje escrito después del hecho: verbos en pasado ("was", "were enrolled"), "early", "closed", "due to".

   Un protocolo escrito al registrar usa futuro ("will be randomized"); una actualización posterior al cierre usa pasado.
3. Si aparecen términos nuevos, ampliar `VOCABULARIO_TERMINACION` y documentarlo en la bitácora.

**Criterio de aceptación:** existe `reportes/detector_fuga_ngramas.csv` y su revisión queda registrada en la bitácora.

#### H17 — Media — Longitudes calculadas antes del filtrado de texto

**Evidencia:** en `construir_tabla_oro`, el paso 3 (`oro.py:431–472`) calcula `longitud_*` y `n_criterios_*` antes de que el paso 5 (`oro.py:485`) filtre el vocabulario en el Análisis 3. Las longitudes conservan las notas de terminación agregadas después del hecho.

**Cambio requerido:** en el modo libre de fuga, recalcular las variables derivadas de texto después del filtrado.

**Criterio de aceptación:** `test_longitudes_despues_de_filtrar` con un texto sintético que contiene "terminated early".

#### H18 — Alta — El Análisis 3 usa la versión actual de campos que cambian

**Evidencia:** las capas bronce, plata y oro contienen la versión 2026 de cada registro. Quitar columnas no revierte los cambios hechos después del registro: sitios, países, brazos, criterios, descripciones o palabras clave. [Seguro] Por eso el Análisis 3 no es "libre de fuga", como dice la bitácora #13; tiene fuga reducida.

**El historial existe, pero hoy no hay acceso automático permitido.** El paquete de R `cthist` (Carlisle, 2022; CRAN 2.1.12) descarga versiones antiguas desde `https://clinicaltrials.gov/api/int/studies/{NCT}?history=true` y `https://clinicaltrials.gov/api/int/studies/{NCT}/history/{n}` [Seguro, leído en su código fuente]. El 2026-11-30 ambas direcciones respondieron **HTTP 403 (acceso prohibido)** a una solicitud automatizada, mientras que la API pública documentada (`https://clinicaltrials.gov/api/v2/studies`) sí respondió. [Seguro] Según una guía externa, la API v2 documentada no ofrece versiones antiguas. [Probable] **No se debe intentar evadir el bloqueo**, por ejemplo simulando un navegador.

**DECISIÓN D5:**

- **Opción recomendada: análisis de sensibilidad.** Correr M0 y M1 del Análisis 3 dos veces: con todas las variables permitidas y sin las variables cambiantes (número de sitios, países y brazos; textos y longitudes de criterios, descripción y palabras clave; `anio_inicio`, `mes_inicio` y `retraso_registro_dias`). Fijar de antemano qué caída de AUC se considera grande (por ejemplo, 0.02):
  - si el desempeño casi no cambia, la fuga por esos campos no explica el resultado;
  - si cae más que el umbral, el resultado principal del Análisis 3 debe ser el del modelo sin ellos.
- **Complemento opcional:** revisión manual de 30 registros de la prueba temporal (15 terminados y 15 completados) en la pestaña de historial del sitio (`https://clinicaltrials.gov/study/<NCT>?tab=history`), comparando la primera versión con la actual. Es uso normal del sitio por personas, no una descarga automática, y aporta evidencia cualitativa para la sección de limitaciones.
- **En todos los casos:** llamar al conjunto "fuga reducida" y declarar la limitación.
- Si ClinicalTrials.gov publica un acceso documentado al historial, retomar la versión 0: permitiría usar la inscripción planeada y la duración prevista.

**Cambio requerido:**

1. Marcar cada variable de la lista de H12 como `estable`, `cambiante` o `prohibida`, y agregar el parámetro `excluir_cambiantes` a `seleccionar_variables`.
2. Correr la sensibilidad para M0 y M1 en el Análisis 3 y guardar `reportes/sensibilidad_cambiantes_analisis3.csv`, con la diferencia pareada y su IC bootstrap (H29).
3. Si se hace la revisión manual, usar la plantilla `docs/revision_manual_historial.csv` (columnas: `nct_id`, `clase`, `variable`, `valor_primera_version`, `valor_actual`).

**Criterio de aceptación:** existe `reportes/sensibilidad_cambiantes_analisis3.csv` y la decisión queda registrada en `experiencia.md`.

#### H19 — Media — Variables nuevas con ganancia esperada

Cada bloque entra solo a A2, con controles de fuga, y su aporte se mide con importancia por permutación agrupada (H36), sin agregar más pruebas de hipótesis.

1. **Área terapéutica.**
   - Indicadores de los términos MeSH ancestro más frecuentes de `browse_conditions` (por ejemplo "Neoplasms"), elegidos con datos de entrenamiento (Anexo B.4).
   - El artículo de referencia propone, como trabajo futuro, segmentar por área terapéutica.
   - `oro.py:68` hoy solo lee `mesh_type`; hay que agregar `mesh_term`.
2. **Historial del patrocinador principal**, calculado solo con información anterior a la fecha de registro de cada estudio (Anexo B.5):
   - número de estudios registrados antes;
   - número de estudios cerrados antes;
   - tasa de terminación previa.

   Hay que excluir al propio estudio si se registró después de terminar.
3. **Inscripción planeada y duración prevista**, solo si se obtiene la versión 0 por una vía permitida; hoy no la hay (H18).

**Criterio de aceptación:**

- `test_historial_patrocinador_no_mira_al_futuro`.
- `test_historial_excluye_al_propio_estudio`.

### E. Diseño de la prueba y modelado

#### H20 — Media — Ajuste de hiperparámetros

**Evidencia:**

- `modelos_m0.py:352–354` ajusta con el entrenamiento de (repetición 0, partición 0) y fija esos valores para las 25 particiones. Esos estudios son datos de prueba en otras particiones.
- En `4fb7d46` no existía una ruta que ajustara A1–A3 (H14). Desde `6ad9c58`, `experimentos.afinar_xgb_en_fold0` ajusta con (repetición 0, partición 0) y reutiliza esos valores en toda la escalera, con el mismo problema.

**Por qué importa:** elegir hiperparámetros con datos que después se usan para evaluar infla un poco el desempeño. Con 20 configuraciones y unos 60,000 estudios el sesgo probablemente es pequeño. [Probable]

**Cambio requerido** (**DECISIÓN D6**):

1. M0 y A0 usan los hiperparámetros publicados (H13): no requieren ajuste.
2. Para A1–A3, opción recomendada: apartar un **conjunto de ajuste** estratificado de 10 % de la cohorte, excluido de las 25 particiones, y hacer ahí la búsqueda de 20 configuraciones con validación cruzada de 3 particiones. El mismo presupuesto para A1, A2 y A3.
3. En el Análisis 3, ajustar solo con 2000–2012, con validación interna temporal: entrenar con 2000–2009 y validar con 2010–2012.
4. Estándar más estricto, si sobra cómputo: validación cruzada anidada.
5. Regenerar las particiones **una sola vez**, junto con D2 y D7.

**Criterio de aceptación:**

- `reportes/conjunto_ajuste.parquet` y las nuevas particiones no comparten ningún `nct_id`; lo verifica una prueba.
- `reportes/hiperparametros_<modelo>.json` registra el espacio de búsqueda y la selección.

#### H21 — Alta — Hipótesis principal ambigua y comparaciones múltiples

**Evidencia:**

- `docs/diseno_prueba.md:46` dice que "M1 supera a M0 en una métrica" si el IC no incluye el cero. Con 5 métricas, ganar en cualquiera infla el error tipo I.
- `evaluacion.generar_reporte_comparativo` (`evaluacion.py:190–221`) compara el modelo propuesto contra cada variante de M0 (4) y cada paso de la escalera (3), en 5 métricas, sin corrección por multiplicidad.
- La referencia sí corrigió con Holm-Bonferroni.

**Cambio requerido** (**DECISIÓN D9**), escrito en `docs/diseno_prueba.md` antes de cualquier corrida:

1. **Hipótesis principal:** A3 (M1) supera a A0 en AUC-ROC en el Análisis 1, con la prueba t corregida y α = 0.05.
2. **Secundarias:** AUC-PR en el Análisis 1; las mismas comparaciones en los Análisis 2 y 3.
3. **Escalera y demás métricas:** p-valores ajustados por Holm (Anexo C.6), o reporte descriptivo con IC.
4. `generar_reporte_comparativo` agrega la columna `p_holm` y marca cuál comparación es la principal.

**Criterio de aceptación:** `test_holm` con un caso calculado a mano; el reporte contiene `p_holm`.

#### H22 — Media — Umbrales distintos entre modelos; matrices de confusión

**Evidencia:** M0 clasifica con umbral 0.5 y M1 con el umbral que maximiza F1 en una validación interna (`diseno_prueba.md:40`). F1 y exactitud balanceada mezclarían el efecto del modelo con el del umbral.

**Cambio requerido.** Dos puntos de operación fijados de antemano, para todos los modelos:

1. **Comparabilidad con la referencia:** umbral 0.5. Solo tiene sentido para modelos entrenados con clases balanceadas o con pesos.
2. **Política de capacidad:** revisar el 20 % de mayor riesgo de cada conjunto de prueba, por rango. Reportar la matriz de confusión, la precisión al 20 %, la sensibilidad al 20 % y el lift al 20 %.

**Matrices de confusión:**

- Calcularlas por partición y sumarlas por repetición; cada estudio aparece una vez por repetición, lo que da 5 matrices.
- Reportar la media y la desviación estándar de los conteos y de las tasas normalizadas.
- La referencia reportó matrices promediadas sobre 5 particiones (suplemento, Figuras 6 y 7): calcular también ese promedio para compararlas.
- El umbral que maximiza F1 queda como análisis secundario.

**Criterio de aceptación:** existe `reportes/matrices_confusion_analisisN.csv`, con columnas modelo, repetición, punto de operación, VP, FP, VN y FN.

#### H23 — Media — Criterio de replicación de M0 y prueba contra una constante

**Evidencia:**

- No hay un criterio escrito para decir que M0 "replicó" a la referencia.
- `evaluacion.comparar_contra_referencia_publicada` (`evaluacion.py:158–185`) aplica la prueba t corregida a "métrica de cada partición − valor publicado" y produce `supera_referencia`.

**Por qué importa:** esa prueba ignora que el valor publicado tiene su propia variabilidad y viene de otra cohorte y otra instantánea. Su resultado no permite afirmar que el modelo "supera a la referencia".

**Cambio requerido:**

1. Fijar de antemano la regla de replicación: "A0 replica si la media de AUC-ROC está en 0.730 ± 0.02 y la de exactitud balanceada en 0.672 ± 0.02".
2. Sustituir `supera_referencia` por `dentro_de_tolerancia` y reportar la diferencia descriptiva con el IC del modelo propio.
3. Explicar las desviaciones esperadas: otra cohorte, TF-IDF ajustado dentro de cada partición e instantánea de 2026.

**Criterio de aceptación:** el reporte no contiene ninguna columna que afirme superioridad sobre la referencia.

#### H24 — Baja — A0 → A1 cambia dos cosas a la vez

**Evidencia:** A1 sustituye el ensamble de 10 submuestras por un solo modelo con pesos. Cambian el manejo del desbalance y el número de modelos.

**Cambio requerido:** documentarlo en la tabla de la escalera. Opcional: un paso intermedio con un solo XGBoost sobre una submuestra 1:1.

#### H25 — Alta — Falta un control negativo con etiquetas permutadas

**Problema:** no hay una prueba que detecte fuga en el flujo completo.

**Cambio requerido:**

1. Implementar `control_etiquetas_permutadas` (Anexo C.5): permutar al azar las etiquetas de entrenamiento de (repetición 0, partición 0), correr el flujo completo (preprocesamiento + modelo) y evaluar con las etiquetas reales de prueba.
2. Repetirlo 5 veces para A0 y A3.
3. Sin fuga, el AUC debe quedar cerca de 0.5. Con unos 15,000 estudios de prueba y 1,743 positivos, la desviación estándar del AUC bajo azar es de aproximadamente 0.007.
4. Regla: si algún AUC sale de 0.5 ± 0.02, se detienen las corridas y se busca la fuga.

Esta es la aplicación de las pruebas de permutación que hace más robusto el estudio: no mejora el modelo, pero detecta errores del flujo.

**Criterio de aceptación:** existe `reportes/control_etiquetas_permutadas.csv`, y la prueba sintética `test_control_permutado_auc_cercano_05` pasa.

#### H26 — Media — Casi duplicados entre particiones

**Problema:** un mismo patrocinador puede registrar estudios con descripciones idénticas o casi idénticas. Si quedan en particiones distintas, los modelos de texto los memorizan y el desempeño se infla. [Probable]

**Cambio requerido:**

1. Medir duplicados exactos con una huella MD5 del texto normalizado (Anexo B.6).
2. Medir casi duplicados con MinHash LSH (`datasketch==2.0.0`): fragmentos de 5 palabras y similitud de Jaccard ≥ 0.9.
3. **DECISIÓN D7:** si 1 % o más de los estudios pertenece a un grupo de duplicados, regenerar las particiones con `StratifiedGroupKFold`, usando el grupo como unidad.

**Criterio de aceptación:** existe `reportes/duplicados_descripcion.csv` con el número de grupos y de estudios afectados.

#### H27 — Baja — Dependencia por patrocinador

**Cambio requerido:** opcional. Una sensibilidad con `GroupKFold` por patrocinador principal estima el desempeño con patrocinadores nuevos. Reportarla como análisis secundario.

#### H28 — Media — Caché por partición, predicciones fuera de muestra y nombres de archivos

**Cambio requerido:**

1. Calcular una sola vez las variables de cada partición (TF-IDF, Doc2Vec y PCA) y guardarlas en `data/oro/cache/rep{r}_fold{k}.npz`, con el hash de la instantánea y la configuración en el nombre o en sus metadatos.
2. Todos los modelos de la escalera leen la misma caché. Así las comparaciones pareadas usan variables idénticas y se ahorra cómputo.
3. Guardar las predicciones fuera de muestra de todos los modelos (H14). Las necesitan las matrices, la calibración, la curva de decisión, los subgrupos y las pruebas pareadas.

**Criterio de aceptación:** `test_cache_invalida_si_cambia_configuracion`.

### F. Evaluación

#### H29 — Alta — El Análisis 3 no tiene comparación pareada

**Evidencia:** `modelos.evaluar_temporal` y `modelos_m0.evaluar_m0_temporal` calculan un IC bootstrap por modelo. Que dos IC se traslapen no prueba que los modelos sean iguales, y que no se traslapen no es la prueba correcta de su diferencia.

**Cambio requerido.** Sobre el conjunto de prueba temporal:

1. **Bootstrap pareado de la diferencia:** los mismos índices remuestreados para ambos modelos (Anexo C.2).
2. **Prueba de permutación pareada para ΔAUC** (Bandos, Rockette y Gur, 2005; Anexo C.3): convertir cada puntaje en rango normalizado e intercambiar al azar, estudio por estudio, los rangos de los dos modelos; 10,000 permutaciones.

**Criterio de aceptación:**

- `test_permutacion_pareada_modelos_iguales`: p > 0.05 con dos modelos idénticos más ruido.
- `test_permutacion_pareada_diferencia_grande`: p < 0.01.
- Existe `reportes/comparacion_pareada_analisis3.csv`.

#### H30 — Alta — Probabilidades no calibradas

**Problema:** el submuestreo 1:1 y `scale_pos_weight` desplazan las probabilidades hacia 0.5, aunque no cambian el orden de los puntajes ni el AUC (Dal Pozzolo et al., 2015). El módulo de despliegue reporta `probabilidad_terminacion` (`prediccion.py:439`) con esas salidas sin corregir.

**Cambio requerido:**

1. **Corrección por la proporción original de clases** (Anexo C.1). Para submuestreo: p = β·pₛ / (β·pₛ − pₛ + 1), con β = n_positivos / n_negativos del entrenamiento original. Para pesos w: β = 1/w.
2. Verificar con curva de confiabilidad por cuantiles, puntaje de Brier, y pendiente e intercepto de calibración en las predicciones fuera de muestra.
3. Si sigue mal calibrado, usar calibración isotónica ajustada dentro del entrenamiento con validación interna.
4. El AUC no cambia con la corrección; F1 y la exactitud balanceada a 0.5 sí cambian. Por eso deben calcularse con el puntaje sin corregir para comparar con la referencia.

**Criterio de aceptación:**

- `test_correccion_probabilidad`: pₛ = 0.5 devuelve la prevalencia original.
- Existe `reportes/calibracion_analisisN.csv`.

#### H31 — Media — Criterio de éxito del negocio impreciso

**Evidencia:** "lift ≥ 2.0 en el 20 % superior en el Análisis 3" no dice con qué modelo, ni si se exige a la estimación o al límite del IC.

**Referencia útil** [Probable, bajo un modelo binormal de varianzas iguales con 11.62 % de prevalencia; calculado para esta auditoría]:

| AUC | Lift al 20 % | Sensibilidad al 20 % | Precisión al 20 % |
|---|---|---|---|
| 0.65 | 1.77 | 0.35 | 0.206 |
| 0.68 | 1.96 | 0.39 | 0.228 |
| 0.70 | 2.09 | 0.42 | 0.243 |
| 0.73 | 2.29 | 0.46 | 0.267 |
| 0.76 | 2.51 | 0.50 | 0.292 |

El criterio equivale a un AUC de aproximadamente 0.69 en la prueba temporal. Revisar el 20 % de mayor riesgo detectaría cerca del 40 % de los terminados.

**Cambio requerido** (**DECISIÓN D8**):

1. Escribir en `diseno_prueba.md` el modelo (M1), el conjunto (prueba temporal), la estimación y el IC.
2. Reportar también el lift con un umbral fijo derivado del entrenamiento: el cuantil 80 de los puntajes fuera de muestra de entrenamiento. Es el umbral que usaría el despliegue y refleja el cambio de la distribución en el tiempo.

#### H32 — Media — Utilidad clínica con curva de decisión

**Problema:** AUC y lift no dicen si revisar los protocolos señalados aporta más que revisar todos o ninguno.

**Cambio requerido:**

1. Análisis de curva de decisión (Vickers y Elkin, 2006) en el Análisis 3, con probabilidades calibradas (H30).
2. Beneficio neto = VP/n − FP/n · pₜ/(1 − pₜ), para pₜ entre 0.05 y 0.40 (Anexo C.4). pₜ expresa cuánto vale evitar una terminación frente al costo de revisar un protocolo viable.
3. Comparar contra "revisar todos" y "revisar ninguno".

**Criterio de aceptación:** existen `reportes/curva_decision_analisis3.csv` y su figura.

#### H33 — Media — Desempeño por subgrupos

**Cambio requerido:**

1. Reportar AUC, AUC-PR y calibración por: tipo de estudio (intervencional u observacional), fase, clase de patrocinador, área terapéutica (oncología frente al resto) y periodo.
2. En el Análisis 3, con IC bootstrap; en el Análisis 1, con la media y la desviación estándar de las particiones.

**Por qué importa:** la cohorte mezcla observacionales (7.8 % terminados) e intervencionales (12.5 %). Parte del AUC puede venir solo de esa diferencia. [Probable]

**Criterio de aceptación:** existe `reportes/subgrupos_analisisN.csv`.

#### H34 — Baja — Empates en `lift_superior`

**Evidencia:** `evaluacion.py:66` desempata por orden original (`argsort` estable). Con puntajes empatados, el resultado depende del orden del archivo.

**Cambio requerido:** desempate aleatorio con semilla (Anexo C.7).

**Criterio de aceptación:** `test_lift_empates_no_dependen_del_orden`.

### G. Interpretabilidad

#### H35 — Media — Plan de SHAP

SHAP indica qué variables usa el modelo para cada predicción. No indica qué causa la terminación: un factor con SHAP alto es un marcador asociado al riesgo, no necesariamente una causa. [Seguro]

**Cambio requerido:**

1. Calcular SHAP sobre datos de prueba (fuera de muestra), no sobre entrenamiento: por ejemplo, 2,000 estudios estratificados por partición de la repetición 0 y el conjunto de prueba temporal completo.
2. Usar el explicador de árboles de XGBoost: `pred_contribs=True` o `shap.TreeExplainer`. Para A0, promediar los SHAP de los 10 modelos en escala logit.
3. Reportar:
   - importancia global por variable y **por familia**: 40 estadísticas, 500 palabras clave, 100 Doc2Vec, adicionales de A2 y PubMedBERT;
   - gráfico de enjambre de las 20 variables interpretables principales;
   - dependencia de las 5 principales;
   - explicación local de 3 protocolos de ejemplo.
4. Los componentes PCA de PubMedBERT y las dimensiones de Doc2Vec no tienen significado individual: se reportan solo como grupo.
5. Advertencia: con variables correlacionadas (sitios, países, multicéntrico), SHAP reparte el crédito entre ellas.

**Criterio de aceptación:** existen `reportes/shap_global_familias.csv` y figuras en `reportes/figuras/`.

#### H36 — Media — Triangulación de la importancia de variables

**Cambio requerido:**

1. **Importancia por permutación agrupada:** caída del AUC al permutar juntas todas las columnas de una familia en el conjunto de prueba (Anexo C.5). Responde "cuánto aporta cada tipo de información".
2. **Ranking de la referencia** (opcional): ANOVA, información mutua y ReliefF con k = 10 (`skrebate==0.8.4`), agregados con Dowdall: DA(f) = Σ 1/posición. Calcularlo solo con datos de entrenamiento.
3. Reportar la correlación de Spearman entre el ranking SHAP y el ranking Dowdall en las 40 variables estadísticas. Si coinciden, los "factores" son robustos al método.

**Criterio de aceptación:** existe `reportes/importancia_triangulada.csv`.

#### H37 — Baja — Cubo OLAP: nombre de medida, variables consecuencia y uso del periodo de prueba

**Evidencia:**

- `exploracion.py:56` llama `lift_terminacion` a una razón de tasas; se confunde con el lift del negocio.
- `exploracion.py:204` agrupa por inscripción final, y la mediana de duración usa la duración real. Son consecuencias de terminar, no predictores.

**Cambio requerido:**

1. Renombrar la medida a `razon_tasas`.
2. Etiquetar las medidas de inscripción y duración como "consecuencias, solo descriptivas".
3. Las decisiones de modelado del Análisis 3 que salgan de la exploración deben basarse solo en 2000–2012.

### H. Despliegue

#### H38 — Alta — El modelo desplegado no es el evaluado

**Evidencia** (`prediccion.py`, commit `4fb7d46`) [Seguro]:

- `PredictorProtocolo` entrena un XGBoost propio: 250 árboles, TF-IDF de 200 términos sobre textos concatenados, sin PubMedBERT por omisión (`prediccion.py:177`, `:326`, `:355`). No es M1 ni ningún modelo de la escalera. El desempeño reportado en el Análisis 3 no aplicaría a este artefacto.
- `umbral_top20_` sale de los puntajes de validación de otro modelo (`mod_val`, entrenado con 80 %; `prediccion.py:344–361`), pero se aplica a `modelo_`, entrenado con 100 %. La bandera de "20 % de mayor riesgo" usa la distribución de otro modelo.
- `probabilidad_terminacion` no está calibrada (H30).
- Las variables cambiantes vienen de la versión 2026 (H18). Un protocolo nuevo trae sitios y países planeados, no finales: lo que el modelo vio al entrenar no coincide con lo que recibe al predecir.

**Cambio requerido:**

1. `PredictorProtocolo` envuelve exactamente la configuración ganadora validada en el Análisis 3, con la misma lista de variables y los mismos hiperparámetros.
2. El umbral del 20 % sale de predicciones fuera de muestra de esa misma configuración: `cross_val_predict` sobre el entrenamiento.
3. Las probabilidades se corrigen o calibran (H30).
4. Ficha del modelo: población de entrenamiento, periodo, desempeño temporal con IC y limitaciones.

**Criterio de aceptación:**

- `test_umbral_top20_mismo_modelo`.
- `test_probabilidad_media_cercana_a_prevalencia` con datos sintéticos.

### I. Documentación

#### H39 — Media — Correcciones al registro

**Cambio requerido** (renglones nuevos; no se borra el historial):

1. Bitácora: corregir la premisa de #13 sobre `enrollment` (H11).
2. Artículo del proyecto: usar 7,904 terminados y señalar la errata del original.
3. Sustituir "libre de fuga" por "fuga reducida" mientras no se use la versión 0 (H18).
4. Citar la referencia completa con DOI. Elkin y Zhu tienen otro artículo de 2021 sobre estudios de COVID-19 (PLOS ONE), que no es la referencia de este proyecto.

#### H40 — Media — Listas de verificación de reporte

**Cambio requerido:**

1. Llenar la lista REFORMS (32 puntos; Kapoor et al., 2024) como anexo del artículo.
2. Escribir una **ficha del modelo** por análisis, al estilo de las *model info sheets* de Kapoor y Narayanan (2023). Debe declarar:
   - el momento de la predicción;
   - qué variables son legítimas en ese momento;
   - la independencia entre entrenamiento y prueba;
   - los controles de fuga aplicados.
3. Opcional: TRIPOD+AI (Collins et al., 2024; 27 puntos). Está pensado para modelos clínicos con pacientes; aquí la unidad es el estudio, así que se aplica por analogía.

**Criterio de aceptación:** existen `docs/ficha_modelo_analisis{1,2,3}.md` y `docs/reforms.md`.

#### H41 — Baja — Datos originales de la referencia

**Evidencia** [Seguro]:

- El repositorio de los autores (`github.com/maggieelkin/ClinicalTrialReports`) solo contiene un README.
- El README enlaza `https://www.cse.fau.edu/~xqzhu/clinical/clinicalTrialsData.zip` (64 MB, con la columna `NCTID`), que respondió 404 el 2026-11-30.
- El Internet Archive no tiene copia de ese archivo.

**Cambio requerido** (acción humana, opcional y de alto valor): escribir al autor de correspondencia (Xingquan Zhu, `xzhu3@fau.edu`, según el suplemento) para pedir el archivo. Con él se podría:

1. replicar sobre exactamente los mismos 68,999 estudios;
2. medir la coincidencia con la cohorte propia (índice de Jaccard);
3. comparar las etiquetas de 2019 con las de 2026.

---

## 4. Herramientas de ciencia de datos: qué incluir y qué no

Criterio: una herramienta entra solo si mejora al menos uno de estos aspectos: validez, desempeño, interpretabilidad, reproducibilidad o utilidad práctica.

| Herramienta | Qué mejora | Decisión | Hallazgo |
|---|---|---|---|
| Base de datos DuckDB con esquema `ctgov` y consultas SQL versionadas | Reproducibilidad, auditoría, doble implementación de la cohorte | Incluir | H02 |
| PostgreSQL local con copia de AACT (`pg_restore`) | Acceso a todas las tablas de AACT | Opcional (riesgo de disco) | H02 |
| Historial de versiones de ClinicalTrials.gov (versión 0) | Validez del Análisis 3; variables planeadas legítimas | Bloqueado para acceso automático (HTTP 403 el 2026-11-30); sustituir por la sensibilidad sin variables cambiantes y la revisión manual opcional | H18 |
| SHAP con explicador de árboles, agrupado por familia | Interpretabilidad, limitación declarada por la referencia | Incluir | H35 |
| Importancia por permutación agrupada | Robustez de la interpretación | Incluir | H36 |
| Prueba de permutación pareada para ΔAUC (Bandos et al., 2005) | Inferencia en el Análisis 3 | Incluir | H29 |
| Control negativo con etiquetas permutadas | Detección de fuga en el flujo completo | Incluir | H25 |
| Matrices de confusión (umbral 0.5 y política del 20 %) | Interpretación operativa; comparabilidad con la referencia | Incluir | H22 |
| Estratificación: validación cruzada (ya existe), bootstrap (ya existe), muestra de validación dentro de la cohorte, conjunto de ajuste, subgrupos | Validez de estimaciones y de etiquetas | Incluir | H07, H20, H33 |
| Calibración (curva de confiabilidad, Brier, corrección por prevalencia) | Probabilidades interpretables en el despliegue | Incluir | H30 |
| Curva de decisión (beneficio neto) | Utilidad clínica del tamizaje de protocolos | Incluir | H32 |
| Corrección de Holm | Control del error tipo I | Incluir | H21 |
| Bootstrap pareado | Intervalos de diferencias | Incluir | H29 |
| Ranking de la referencia (ANOVA, información mutua, ReliefF + Dowdall) | Replicación de los "factores clave"; triangulación con SHAP | Opcional | H36 |
| MinHash LSH para casi duplicados | Validez de la validación cruzada con texto | Condicional (medir primero) | H26 |
| Clasificador BERT de motivos de terminación (Open Targets) | Validación externa de la etiqueta del Análisis 2 | Opcional | H09 |
| Cubo OLAP en SQL (`GROUP BY CUBE`/`ROLLUP`) | Verificación cruzada de `exploracion.py`; práctica de almacén de datos | Opcional | H02, Anexo B.3 |
| Reglas de asociación (FP-Growth, `mlxtend==0.25.0`) sobre variables de diseño | Perfiles de riesgo interpretables | Opcional, solo con datos de entrenamiento y solo exploratorio; no mejora el desempeño | — |
| Curvas de aprendizaje | Saber si más datos ayudarían | Opcional | — |
| Prueba de permutación de etiquetas como p-valor del modelo (`permutation_test_score`) | Ninguna aquí: con unos 75,000 estudios y AUC cercano a 0.73, el p-valor será el mínimo posible; además exige reentrenar cientos de veces | Descartar | — |
| Sobremuestreo sintético (SMOTE) | No mejora frente a pesos de clase y genera textos y representaciones sintéticas sin sentido | Descartar | — |
| Agrupamiento sin pregunta asociada (k-means, k-prototipos) | Ninguna para las preguntas del proyecto | Descartar | — |
| Más algoritmos (LightGBM, CatBoost) | Aumenta las comparaciones múltiples sin responder la pregunta | Descartar | — |
| Ajuste fino de PubMedBERT | Costo alto; riesgo de sobreajuste y de aprender texto escrito después del cierre | Trabajo futuro | — |

**Aclaración sobre las pruebas de permutación:** no hacen más robusto al modelo. Responden si un resultado podría deberse al azar (H29), si el flujo tiene fuga (H25) o cuánto aporta un grupo de variables (H36). [Seguro]

---

## 5. Plan de ejecución ordenado

**URGENTE, antes de que Ibrahim anote:** Fase 1.

| Fase | Contenido | Hallazgos | Decisiones | Depende de |
|---|---|---|---|---|
| 0 | Congelar datos y entorno | H01, H03 | D1 | — |
| 1 | Etiquetas del Análisis 2: muestra dentro de la cohorte y manual | H07, H08, H09 | D3 | Fase 0 |
| 2 | Pre-registro en `diseno_prueba.md`: hipótesis, umbrales, replicación, negocio, multiplicidad, variables permitidas | H10, H12 (lista), H21, H22, H23, H31 | D8, D9 | — |
| 3 | Variables y fuga: M0 fiel, implementación única, longitudes y PubMedBERT por campo | H11, H12, H13, H14, H15, H17 | D4 | Fase 2 |
| 4 | Base de datos DuckDB y consultas SQL | H02, H19 | — | Fase 0 |
| 5 | Cohortes y particiones, regeneradas una sola vez | H04, H05, H06, H20, H26 | D2, D6, D7 | Fases 0, 3, 4 |
| 6 | Análisis 3: sensibilidad sin variables cambiantes y detector de fuga residual | H18, H16 | D5 | Fase 5 |
| 7 | Corridas: control negativo → replicación de M0 → escalera, con caché | H25, H23, H24, H28, H27 | — | Fases 3, 5 |
| 8 | Evaluación | H22, H29, H30, H31, H32, H33, H34 | — | Fase 7 |
| 9 | Interpretabilidad | H35, H36, H37 | — | Fase 7 |
| 10 | Despliegue y documentación | H38, H39, H40, H41 | — | Fases 8, 9 |

Correspondencia con `docs/backlog.md`: la Fase 0 sustituye a S0; la Fase 1 debe cerrarse antes de P1-M1 y P1-I1; la Fase 3 reabre P2-O1, P2-O2, P2-M1 y P2-M2; la Fase 10 reabre P3-O2, que el backlog marca como terminada.

### Lista "listo para modelar" (todas deben cumplirse antes de la Fase 7)

- [ ] `verificar_instantanea()` aprobada en las tres computadoras.
- [ ] `diseno_prueba.md` contiene la hipótesis principal, los puntos de operación, la regla de replicación, el criterio del negocio y la corrección por multiplicidad, con fecha anterior a cualquier corrida.
- [ ] `test_ninguna_variable_prohibida_en_ningun_modelo` pasa.
- [ ] M0 produce 40 + 500 + 100 variables con la configuración de la referencia.
- [ ] Existe una sola implementación de A0.
- [ ] Las particiones y el conjunto de ajuste están regenerados (si cambió la cohorte) y versionados.
- [ ] La muestra de validación está dentro de la cohorte y el manual de anotación existe.
- [ ] `pytest -q` pasa completo en el entorno del proyecto.

---

## 6. Puntos descoordinados por verificar

Esta sección es para el equipo. Cada punto dice qué se observó, quién lo verifica y cómo. Lo marcado como decisión se resuelve en reunión de equipo, no por separado. Las respuestas se anotan en la tabla 6.11.

### 6.1 Resumen por integrante

| Integrante | Qué verificar | Puntos |
|---|---|---|
| Ibrahim | Fecha y huellas de su extracción bronce; con qué datos ejecutará S0-1 | 6.2, 6.7 |
| Magno | Fecha de su extracción; productos generados con ella; decisión de la bitácora #13; qué implementación de M0 usará | 6.2, 6.3, 6.4, 6.5, 6.8 |
| Omar | Qué implementación de M0 usará; nombres de archivos; particiones del Análisis 2; módulo de despliegue | 6.3, 6.4, 6.6, 6.9 |
| Todos | Decisiones D1 a D9; no anotar la muestra todavía; no descargar versiones antiguas | 6.8, 6.10, sección 1 |

### 6.2 Dos instantáneas de AACT (H01, D1)

- **Actualización (`29772bc`):** Magno declaró oficial la extracción del 2026-11-30T19:28:50 y regeneró reportes, conteos y particiones (74,994). En GitHub ya coinciden. Falta: que el equipo ratifique D1, registrar las huellas SHA-256 y que Ibrahim reemplace su capa bronce local por la oficial.
- **Observado en `4fb7d46`:** los reportes y las particiones (Ibrahim) tenían 74,993 estudios de replicación y 86,980 temporales. La capa oro (Magno) tenía 74,994 y 86,989.
- **Verificado en esta auditoría:** el estudio sobrante en replicación es `NCT01831115`. Su registro se actualizó en ClinicalTrials.gov el 2026-11-26 y el cambio se publicó el 2026-11-30; los datos de la extracción de Ibrahim llegan al 2026-11-25 (detalle en H01). Los 9 estudios temporales de diferencia no se pueden identificar, porque la lista temporal de Ibrahim no está versionada.
- **Cómo verificar** (cada quien en su computadora, desde la raíz del repositorio):

```bash
# 1. Fecha de tu extracción y número de estudios en AACT
python -c "import json; m=json.load(open('data/bronze/manifiesto.json')); print(m['fecha_extraccion_utc'], m['aact_max_updated_at'], m['tablas']['studies']['renglones'])"

# 2. Huella SHA-256 de tus archivos bronce (para comparar entre computadoras)
python -c "import glob, hashlib; [print(hashlib.sha256(open(f, 'rb').read()).hexdigest(), f) for f in sorted(glob.glob('data/bronze/*.parquet'))]"

# 3. Estudios que difieren entre tu capa oro y las particiones versionadas
python -c "import pandas as pd; o=set(pd.read_parquet('data/oro/tabla_replicacion.parquet', columns=['nct_id'])['nct_id']); p=set(pd.read_parquet('reportes/particiones_replicacion.parquet', columns=['nct_id'])['nct_id']); print('solo en oro:', sorted(o-p)); print('solo en particiones:', sorted(p-o))"
```

- **Qué decidir:** D1. Después, cada quien regenera sus capas plata y oro desde la instantánea oficial.
- **Qué no hacer:** relajar la verificación de identificadores de `_alinear_con_particiones` para que el código corra. Descartar estudios en silencio oculta la diferencia.

### 6.3 Productos ya generados con la instantánea de Magno (H01, H15)

- **Observado:** la capa oro de Magno ya se usó para extraer los embeddings de PubMedBERT (el commit `d7ba3e2` marca esa tarea como completa). En la copia de Omar también se generaron, sin versionar, las salidas del cubo OLAP y un predictor de despliegue a partir de esa capa.
- **Por qué importa:** si D1 elige otra instantánea, esos productos se recalculan. Los embeddings, además, se calcularon con el texto concatenado y truncado a 512 subpalabras (H15).
- **Qué verificar:** cada quien lista qué archivos de `data/oro/` y `reportes/` generó y con qué capa oro.

### 6.4 Dos implementaciones de M0 y de la escalera (H13, H14, D4)

- **Observado:** `modelos.py` (Magno) define M0 sin TF-IDF ni Doc2Vec y sin búsqueda de hiperparámetros. `modelos_m0.py` y `caracteristicas_m0.py` (Omar) definen M0 con TF-IDF, Doc2Vec y búsqueda. Ninguna sigue la especificación publicada (Anexo A).
- **Desde `6ad9c58`:** `experimentos.py` (Magno) arma la escalera con `modelos.py`. A0 usa `COLUMNAS_BASE_M0`, que incluye `enrollment` y `enrollment_type` (H11); A2 y A3 usan `conjunto_variables="m1"`, que incluye variables prohibidas (H12). Hay dos ejecutores con distintas variables para M0/A0: `experimentos.py` y `modelos_m0.py`.
- **Cómo verificar:** `grep -n "EnsambleSubmuestreo\|COLUMNAS_BASE_M0\|PreprocesadorM0" src/augurium/*.py`
- **Qué decidir:** D4, antes de cualquier corrida.

### 6.5 Presupuesto de ajuste desigual (H20)

- **Observado:** M0 se ajusta con 20 configuraciones (`modelos_m0.buscar_hiperparametros_m0`). En `4fb7d46`, nada llamaba a `modelos.buscar_hiperparametros`; desde `6ad9c58`, `experimentos.afinar_xgb_en_fold0` la usa con el entrenamiento de (repetición 0, partición 0) y aplica esos valores a toda la escalera A0–A3 (H20).
- **Cómo verificar:** `grep -rn "buscar_hiperparametros(" src notebooks tests`

### 6.6 Archivos de resultados y particiones del Análisis 2 (H14, H01)

- **Observado:**
  - El cuaderno lee `reportes/resultados_analisis{1,2,3}.csv`. Desde `6ad9c58`, `experimentos.py` escribe `resultados_analisis1.csv` y `resultados_analisis3.csv` (escalera A0–A3), y `modelos_m0.py` escribe `resultados_m0_analisis{1,2,3}.csv` (M0 con 4 algoritmos). Cada ejecutor usa variables distintas para M0/A0.
  - `particiones_analisis2.parquet` puede crearse desde dos lugares (`etiquetas.ejecutar_flujo_arbitraje` y `modelos_m0 --analisis 2`), siempre a partir de la capa oro local. Con instantáneas distintas, cada quien obtendría particiones distintas.
- **Qué acordar:** un solo nombre por archivo de resultados, y una sola persona que genere y versione `particiones_analisis2.parquet` desde la instantánea oficial.

### 6.7 La tarea S0-1 no dice qué instantánea usar

- **Observado:** S0-1 del backlog pide a Ibrahim volver a ejecutar la limpieza "sobre `data/bronze/`", sin decir cuál extracción.
- **Qué hacer:** esperar D1.

### 6.8 Bitácora #13 frente al artículo y muestra de validación (H11, H07, D3)

- **Observado:** la bitácora #13 conserva `enrollment` para "replicar M0", pero la Tabla 1 del suplemento (columna izquierda, 40 variables) no incluye la inscripción. La muestra de 400 del Análisis 2 incluye 118 estudios NCT04 a NCT07 y 26 motivos que mencionan COVID-19.
- **Actualización (`6ad9c58`):** Magno ya anotó la muestra: 160 positivos en 400, y solo 93 de esos estudios pertenecen a la cohorte.
- **Quién verifica:** Magno revisa la Tabla 1 del suplemento (enlace en el Anexo D). Ibrahim no anota hasta que se decida D3; H07 propone cómo conservar el trabajo de Magno.

### 6.9 Despliegue (H38)

- **Observado:** el backlog marca P3-O2 como terminada, pero `prediccion.py` entrena un modelo distinto del que se evalúa, y su umbral del 20 % sale de otro modelo.
- **Qué hacer:** reabrir P3-O2 después de la Fase 8.

### 6.10 Historial de versiones bloqueado (H18)

- **Observado:** el 2026-11-30, el servicio de versiones antiguas de ClinicalTrials.gov respondió HTTP 403 a solicitudes automatizadas.
- **Qué hacer:** nadie debe intentar descargar versiones antiguas de forma automática ni evadir el bloqueo.

### 6.11 Registro de respuestas

| Punto | Responsable | Respuesta o evidencia | Fecha |
|---|---|---|---|
| 6.2 Fecha, conteo y huellas de la extracción | Ibrahim | | |
| 6.2 Fecha, conteo y huellas de la extracción | Magno | | |
| 6.3 Archivos generados con la capa oro de Magno | Magno, Omar | | |
| 6.4 D4: implementación única de M0 | Todos | | |
| 6.6 Nombres de archivos y responsable de `particiones_analisis2.parquet` | Todos | | |
| 6.8 Revisión de la Tabla 1 del suplemento | Magno | | |
| D1 a D9 (sección 1) | Todos | Acta en `docs/experiencia.md` | |

---

## 7. Cambios en GitHub después de la auditoría (revisión parcial)

Revisados el 2026-11-30 a las 22:50 CST, solo en lo que afecta a los hallazgos.

| Commit | Autor | Qué cambia | Efecto sobre la auditoría |
|---|---|---|---|
| `29772bc` | Magno | Declara oficial la extracción del 2026-11-30T19:28:50 y regenera reportes, conteos y particiones (74,994 / 86,989; las particiones incluyen `NCT01831115`) | Resuelve en GitHub la diferencia de H01. Pendiente: ratificar D1 en equipo, registrar huellas SHA-256 (H01, pasos 2 y 3) y sincronizar la copia de Ibrahim. Las particiones se regenerarán otra vez si cambian la cohorte o el método de ajuste (H04, H20, H26) |
| `6ad9c58` | Magno | Anota los 400 estudios de `muestra_magno.csv` (160 positivos) | Solo 93 de los 400 pertenecen a la cohorte. Ver la propuesta actualizada de H07 y D3 |
| `6ad9c58` | Magno | Agrega `experimentos.py`, ejecutor de los Análisis 1 y 3 y de SHAP | Usa `modelos.py`: A0 incluye `enrollment` y `enrollment_type` (H11); A2 y A3 usan todas las columnas de oro, incluidas las prohibidas (H12); afina en (repetición 0, partición 0) y aplica esos valores a toda la escalera (H20); convive con `modelos_m0.py` como segundo ejecutor (H14) |
| `6ad9c58` | Magno | Agrega `interpretabilidad.py` | No auditado |

---

## Anexo A. Especificación de las 40 variables estadísticas de M0

Fuente: suplemento del artículo, Tabla 1, columna "Statistics Features", que lista las 40. La correspondencia con AACT es propia de esta auditoría; las marcadas **[Supuesto]** deben documentarse como supuestos en `experiencia.md`.

| # | Nombre en la referencia | Definición propuesta sobre AACT | Certeza |
|---|---|---|---|
| 1 | Eligibility Words | Número de palabras del texto completo de `eligibilities.criteria` | Probable |
| 2 | No Eligibility Requirements | 1 si `criteria` es nulo o vacío | Supuesto |
| 3 | Inclusion Words | Palabras del bloque de inclusión (antes de "Exclusion Criteria") | Probable |
| 4 | Number Countries | Países distintos no removidos en `countries` | Probable |
| 5 | Phase 1 | 1 si la fase incluye Phase 1 (`PHASE1`, `PHASE1_PHASE2`, `EARLY_PHASE1`) | Supuesto |
| 6 | Eligibility Lines | Renglones no vacíos del texto completo | Probable |
| 7 | Number Arms | `number_of_arms`; si es nulo, `number_of_groups` | Probable |
| 8 | Industry Sponsor | 1 si la clase del patrocinador principal es `INDUSTRY` | Seguro |
| 9 | Average Inclusion Words | Palabras de inclusión / renglones de inclusión | Probable |
| 10 | Average Eligibility Words | Palabras totales / renglones totales | Probable |
| 11 | Exclusion Words | Palabras del bloque de exclusión | Probable |
| 12 | Number Officials | Renglones de `overall_officials` | Seguro |
| 13 | Average Exclusion Words | Palabras de exclusión / renglones de exclusión | Probable |
| 14 | Random Groups | 1 si `allocation = RANDOMIZED` | Probable |
| 15 | Eligibility Numbers | Números (`\d+(\.\d+)?`) en el texto completo | Probable |
| 16 | Inclusion Lines | Renglones no vacíos del bloque de inclusión | Probable |
| 17 | Exclusion Lines | Renglones no vacíos del bloque de exclusión | Probable |
| 18 | Healthy Volunteer | 1 si `healthy_volunteers` es verdadero | Seguro |
| 19 | Exclusion Numbers | Números en el bloque de exclusión | Probable |
| 20 | Responsible Party: Sponsor | 1 si `responsible_party_type = SPONSOR` | Probable |
| 21 | Inclusion Numbers | Números en el bloque de inclusión | Probable |
| 22 | No Phase | 1 si la fase es `NOT_APPLICABLE` o falta | Supuesto |
| 23 | Number Sites | Renglones de `facilities` | Seguro |
| 24 | Phase 2 | 1 si la fase incluye Phase 2 (`PHASE2`, `PHASE1_PHASE2`, `PHASE2_PHASE3`) | Supuesto |
| 25 | Number Collaborators | Renglones de `sponsors` con rol colaborador | Seguro |
| 26 | Main Country: USA | 1 si `pais_principal = "United States"` | Seguro |
| 27 | Has Expanded Access | `has_expanded_access` | Seguro |
| 28 | Has DMC | `has_dmc` | Seguro |
| 29 | Has Oversight | 1 si existe información de supervisión (`has_dmc`, `is_fda_regulated_drug` o `is_fda_regulated_device` no nulos) | Especulando |
| 30 | Uses Blinding | 1 si `masking` no es `NONE` ni falta | Probable |
| 31 | Responsible Party: Investigator | 1 si `responsible_party_type` es `PRINCIPAL_INVESTIGATOR` o `SPONSOR_INVESTIGATOR` | Supuesto |
| 32 | Placebo Group | 1 si algún `design_groups.group_type = PLACEBO_COMPARATOR` | Probable |
| 33 | Industry Collaborator | 1 si la clase más frecuente entre colaboradores es `INDUSTRY` (empate: la primera listada) | Seguro |
| 34 | Responsible Party: None Listed | 1 si `responsible_party_type` falta | Probable |
| 35 | Phase 3 | 1 si la fase incluye Phase 3 (`PHASE3`, `PHASE2_PHASE3`) | Supuesto |
| 36 | Interventional Study | 1 si `study_type = INTERVENTIONAL` | Seguro |
| 37 | FDA Regulation | 1 si `is_fda_regulated_drug` o `is_fda_regulated_device` es verdadero | Probable |
| 38 | Gender Restriction | 1 si `gender` es `FEMALE` o `MALE` | Probable |
| 39 | Phase 4 | 1 si `phase = PHASE4` | Probable |
| 40 | Age Restriction | 1 si hay edad mínima o máxima | Probable |

Reglas comunes:

- Los nombres de categoría son los de la capa plata. Fase: `EARLY_PHASE1`, `PHASE1`, `PHASE1_PHASE2`, `PHASE2`, `PHASE2_PHASE3`, `PHASE3`, `PHASE4`, `NOT_APPLICABLE` y `MISSING`.
- Los valores binarios faltantes valen 0, porque en el XML de 2019 el elemento simplemente no aparecía. [Supuesto]
- Separación de bloques: buscar los encabezados "Inclusion Criteria" y "Exclusion Criteria" sin distinguir mayúsculas. Si no hay encabezados, todo el texto cuenta como inclusión y la exclusión vale 0. [Supuesto]

Configuración de texto y modelos de la referencia: ver la tabla de H13.

---

## Anexo B. Consultas SQL (DuckDB)

### B.1 Módulo `src/augurium/basedatos.py` (esqueleto)

```python
"""Base de datos analítica local (DuckDB) con el esquema de AACT sobre las capas del proyecto."""
from __future__ import annotations

import duckdb

from augurium import config as cfg

RUTA_DB = cfg.DATOS / "aact.duckdb"
DIR_SQL = cfg.RAIZ / "sql"
CAPAS = {"ctgov": cfg.BRONCE, "plata": cfg.PLATA, "oro": cfg.ORO}


def conectar(solo_lectura: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(RUTA_DB), read_only=solo_lectura)


def crear_esquemas(con: duckdb.DuckDBPyConnection) -> None:
    """Una vista por archivo Parquet; no copia datos."""
    for esquema, carpeta in CAPAS.items():
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {esquema}")
        for archivo in sorted(carpeta.glob("*.parquet")):
            ruta = archivo.resolve().as_posix().replace("'", "''")
            con.execute(
                f'CREATE OR REPLACE VIEW {esquema}."{archivo.stem}" '
                f"AS SELECT * FROM read_parquet('{ruta}')"
            )


def ejecutar_sql(con: duckdb.DuckDBPyConnection, nombre: str, **parametros):
    """Ejecuta sql/<nombre> con parámetros con nombre ($parametro) y devuelve un DataFrame."""
    texto = (DIR_SQL / nombre).read_text(encoding="utf-8")
    return con.execute(texto, parametros).df()
```

Cada archivo de `sql/` contiene una sola sentencia `SELECT`.

### B.2 `sql/10_cohorte_replicacion.sql` — cohorte con trazabilidad por paso

Devuelve un renglón por estudio de AACT con el primer criterio que lo excluye (`paso_excluido`), o `NULL` si pertenece a la cohorte. Los conteos por paso salen de agrupar `paso_excluido`.

```sql
-- Parámetros: $inicio_min (DATE), $termino_limite (DATE), $registro_limite (DATE o NULL),
--             $base_paises ('cohorte' o 'registro'), $n_paises (INTEGER)
WITH sitios AS (
    SELECT nct_id, country, count(*) AS n_sitios, min(id) AS primer_id
    FROM ctgov.facilities
    WHERE country IS NOT NULL
    GROUP BY nct_id, country
),
pais_por_sitios AS (
    SELECT nct_id, country AS pais_principal
    FROM sitios
    QUALIFY row_number() OVER (PARTITION BY nct_id ORDER BY n_sitios DESC, primer_id ASC) = 1
),
pais_respaldo AS (
    SELECT c.nct_id, c.name AS pais_principal
    FROM ctgov.countries AS c
    WHERE coalesce(c.removed, FALSE) = FALSE
      AND c.name IS NOT NULL
      AND c.nct_id NOT IN (SELECT nct_id FROM pais_por_sitios)
    QUALIFY row_number() OVER (PARTITION BY c.nct_id ORDER BY c.id) = 1
),
pais AS (
    SELECT * FROM pais_por_sitios
    UNION ALL
    SELECT * FROM pais_respaldo
),
con_kw AS (
    SELECT DISTINCT nct_id FROM ctgov.keywords
    WHERE nullif(trim(name), '') IS NOT NULL
),
con_desc AS (
    SELECT DISTINCT nct_id FROM ctgov.detailed_descriptions
    WHERE nullif(trim(description), '') IS NOT NULL
),
base AS (
    SELECT s.nct_id, s.overall_status, s.study_type, s.start_date, s.completion_date,
           s.study_first_submitted_date, p.pais_principal,
           s.overall_status IN ('COMPLETED', 'TERMINATED')                         AS ok1,
           s.start_date >= $inicio_min                                             AS ok2,
           s.completion_date < $termino_limite                                     AS ok3,
           ($registro_limite IS NULL OR s.study_first_submitted_date < $registro_limite) AS ok3b,
           (k.nct_id IS NOT NULL AND d.nct_id IS NOT NULL)                         AS ok5
    FROM ctgov.studies AS s
    LEFT JOIN pais AS p USING (nct_id)
    LEFT JOIN con_kw AS k USING (nct_id)
    LEFT JOIN con_desc AS d USING (nct_id)
),
top_paises AS (
    SELECT pais_principal
    FROM base
    WHERE pais_principal IS NOT NULL
      AND (
            ($base_paises = 'cohorte'
             AND coalesce(ok1, FALSE) AND coalesce(ok2, FALSE)
             AND coalesce(ok3, FALSE) AND coalesce(ok3b, FALSE))
         OR ($base_paises = 'registro'
             AND coalesce(study_first_submitted_date < $registro_limite, TRUE))
      )
    GROUP BY pais_principal
    ORDER BY count(*) DESC, pais_principal
    LIMIT $n_paises
)
SELECT nct_id, overall_status, study_type, start_date, completion_date,
       study_first_submitted_date, pais_principal,
       CAST(overall_status = 'TERMINATED' AS INTEGER) AS terminado,
       CASE
           WHEN NOT coalesce(ok1, FALSE)  THEN '1_estado'
           WHEN NOT coalesce(ok2, FALSE)  THEN '2_inicio'
           WHEN NOT coalesce(ok3, FALSE)  THEN '3_termino'
           WHEN NOT coalesce(ok3b, FALSE) THEN '3b_registro'
           WHEN pais_principal IS NULL
             OR pais_principal NOT IN (SELECT pais_principal FROM top_paises) THEN '4_pais'
           WHEN NOT ok5 THEN '5_textos'
       END AS paso_excluido
FROM base
ORDER BY nct_id;
```

Con `$base_paises = 'cohorte'` y `$registro_limite = NULL`, reproduce `cohorte.seleccionar_cohorte_replicacion`. Si dos países empatan en el lugar 25, el desempate alfabético puede diferir del de pandas; se documenta.

### B.3 `sql/30_cubo_olap.sql` — cubo con `GROUP BY CUBE`

```sql
SELECT study_type, phase, patrocinador_principal_clase,
       GROUPING(study_type, phase, patrocinador_principal_clase) AS nivel_agregacion,
       count(*)                 AS n_estudios,
       sum(terminado)           AS n_terminados,
       round(avg(terminado), 4) AS tasa_terminacion
FROM oro.tabla_replicacion
GROUP BY CUBE (study_type, phase, patrocinador_principal_clase)
HAVING count(*) >= 30
ORDER BY nivel_agregacion, n_estudios DESC;
```

`nivel_agregacion` = 0 es el detalle completo; el valor máximo es el total general. `ROLLUP (periodo_inicio, anio_inicio)` produce el ascenso de nivel en la jerarquía temporal.

### B.4 `sql/40_area_terapeutica.sql` — términos MeSH por estudio

```sql
-- Verificar antes los valores reales: SELECT DISTINCT mesh_type FROM ctgov.browse_conditions;
SELECT nct_id, lower(mesh_term) AS termino_mesh, lower(mesh_type) AS tipo
FROM ctgov.browse_conditions
WHERE mesh_term IS NOT NULL;
```

En Python, con datos de entrenamiento: elegir los K = 20 términos ancestro más frecuentes y crear un indicador por término y estudio. No inventar nombres de categorías: salen de los datos.

### B.5 `sql/50_historial_patrocinador.sql` — experiencia previa sin mirar al futuro

```sql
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
```

Notas:

- El marco `RANGE` asigna el mismo acumulado a las fechas empatadas.
- La unión `ASOF` toma el último cierre estrictamente anterior a la fecha de registro.
- Las restas quitan al propio estudio cuando se registró después de terminar.
- La tasa previa = `n_previos_terminados / n_previos_cerrados` (nula si el denominador es 0).
- Limitación: el estado de los estudios anteriores es el de 2026, no el que se conocía en la fecha de registro.

### B.6 `sql/60_calidad.sql` y `sql/61_duplicados_descripcion.sql`

```sql
-- 60_calidad.sql: debe reproducir los conteos de la bitácora #5 y #9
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
```

```sql
-- 61_duplicados_descripcion.sql: duplicados exactos dentro de la cohorte
SELECT md5(lower(regexp_replace(description, '\s+', ' ', 'g'))) AS huella,
       count(*)     AS n,
       list(nct_id) AS estudios
FROM ctgov.detailed_descriptions
WHERE nct_id IN (SELECT nct_id FROM oro.cohorte_replicacion)
GROUP BY huella
HAVING count(*) > 1
ORDER BY n DESC;
```

---

## Anexo C. Fragmentos de referencia en Python

Cada función debe ir a su módulo (`evaluacion.py` o un `controles.py` nuevo) con su prueba.

### C.1 Corrección de probabilidades (Dal Pozzolo et al., 2015)

```python
import numpy as np

def corregir_probabilidad(p_s, beta):
    """p_s: probabilidad del modelo entrenado con submuestreo 1:1.
    beta: n_positivos / n_negativos del entrenamiento ORIGINAL (tasa de muestreo de la clase mayoritaria)."""
    p_s = np.asarray(p_s, dtype=float)
    return beta * p_s / (beta * p_s - p_s + 1.0)

def corregir_probabilidad_pesos(p_w, w):
    """Para scale_pos_weight = w (= n_negativos / n_positivos): equivale a beta = 1 / w."""
    return corregir_probabilidad(p_w, 1.0 / w)
```

Comprobación: con pₛ = 0.5 y β = 8,717 / 66,276 se obtiene 0.1162, la prevalencia.

### C.2 Bootstrap pareado de la diferencia

```python
def bootstrap_diferencia_pareada(y, s0, s1, funcion, n=2000, semilla=0):
    y, s0, s1 = np.asarray(y), np.asarray(s0), np.asarray(s1)
    rng = np.random.default_rng(semilla)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    difs = np.empty(n)
    for b in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        difs[b] = funcion(y[idx], s1[idx]) - funcion(y[idx], s0[idx])
    obs = funcion(y, s1) - funcion(y, s0)
    return obs, float(np.quantile(difs, 0.025)), float(np.quantile(difs, 0.975))
```

### C.3 Prueba de permutación pareada para ΔAUC (Bandos et al., 2005)

```python
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

def permutacion_pareada_auc(y, s0, s1, n_perm=10_000, semilla=0):
    """H0: los rangos de ambos modelos son intercambiables estudio por estudio."""
    y = np.asarray(y)
    r0 = rankdata(s0) / len(s0)  # rangos normalizados: escalas comparables
    r1 = rankdata(s1) / len(s1)
    obs = roc_auc_score(y, r1) - roc_auc_score(y, r0)
    rng = np.random.default_rng(semilla)
    extremos = 0
    for _ in range(n_perm):
        cambio = rng.random(len(y)) < 0.5
        a, b = np.where(cambio, r1, r0), np.where(cambio, r0, r1)
        if abs(roc_auc_score(y, b) - roc_auc_score(y, a)) >= abs(obs):
            extremos += 1
    return obs, (extremos + 1) / (n_perm + 1)
```

### C.4 Beneficio neto (Vickers y Elkin, 2006)

```python
import pandas as pd

def beneficio_neto(y, p, umbrales=np.arange(0.05, 0.41, 0.01)):
    y, p = np.asarray(y), np.asarray(p)
    n, prev = len(y), y.mean()
    filas = []
    for pt in umbrales:
        pred = p >= pt
        vp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        peso = pt / (1 - pt)
        filas.append({
            "umbral": round(float(pt), 2),
            "beneficio_neto": vp / n - fp / n * peso,
            "revisar_todos": prev - (1 - prev) * peso,
            "revisar_ninguno": 0.0,
        })
    return pd.DataFrame(filas)
```

### C.5 Control negativo e importancia por permutación agrupada

```python
def control_etiquetas_permutadas(ajustar_y_puntuar, df_ent, y_ent, df_pru, y_pru, n_perm=5, semilla=0):
    """ajustar_y_puntuar(df_ent, y_ent, df_pru) -> puntajes de prueba; reentrena TODO el flujo."""
    rng = np.random.default_rng(semilla)
    return np.array([
        roc_auc_score(y_pru, ajustar_y_puntuar(df_ent, rng.permutation(y_ent), df_pru))
        for _ in range(n_perm)
    ])  # aceptación: todos los valores en 0.5 ± 0.02

def importancia_permutacion_grupos(modelo, X, y, grupos, n_rep=5, semilla=0):
    """X denso de PRUEBA; grupos: {nombre: [índices de columna]}; devuelve la caída media del AUC."""
    base = roc_auc_score(y, modelo.predict_proba(X)[:, 1])
    rng = np.random.default_rng(semilla)
    filas = []
    for nombre, cols in grupos.items():
        caidas = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(X.shape[0])][:, cols]
            caidas.append(base - roc_auc_score(y, modelo.predict_proba(Xp)[:, 1]))
        filas.append({"grupo": nombre, "caida_auc_media": np.mean(caidas),
                      "caida_auc_de": np.std(caidas, ddof=1)})
    return pd.DataFrame(filas).sort_values("caida_auc_media", ascending=False)
```

### C.6 Corrección de Holm

```python
def holm(p_valores):
    p = np.asarray(p_valores, dtype=float)
    m = len(p)
    ajustados = np.empty(m)
    acumulado = 0.0
    for k, i in enumerate(np.argsort(p)):
        acumulado = max(acumulado, min(1.0, (m - k) * p[i]))
        ajustados[i] = acumulado
    return ajustados
```

### C.7 Lift con desempate aleatorio

```python
def lift_superior(y, puntaje, fraccion=0.20, semilla=0):
    y, s = np.asarray(y), np.asarray(puntaje, dtype=float)
    k = max(1, int(np.ceil(fraccion * len(y))))
    desempate = np.random.default_rng(semilla).random(len(y))
    orden = np.lexsort((desempate, -s))[:k]  # primero puntaje descendente, luego desempate
    return float(y[orden].mean() / y.mean())
```

### C.8 Versión 0: no implementar una descarga automática

El 2026-11-30, `https://clinicaltrials.gov/api/int/studies/{NCT}?history=true` y `https://clinicaltrials.gov/api/int/studies/{NCT}/history/{n}` respondieron HTTP 403 a solicitudes automatizadas. No implementes un descargador ni intentes evadir el bloqueo. Retómalo solo si ClinicalTrials.gov publica un acceso documentado (H18).

---

## Anexo D. Referencias verificadas

1. Elkin, M. E. y Zhu, X. (2021). Predictive modeling of clinical trial terminations using feature engineering and embedding learning. *Scientific Reports*, 11, 3446. https://doi.org/10.1038/s41598-021-82840-x (texto completo: PMC7876037; suplemento: https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-021-82840-x/MediaObjects/41598_2021_82840_MOESM1_ESM.pdf).
2. Nadeau, C. y Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
3. Bandos, A. I., Rockette, H. E. y Gur, D. (2005). A permutation test sensitive to differences in areas for comparing ROC curves from a paired design. *Statistics in Medicine*, 24(18), 2873–2893.
4. Ojala, M. y Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research*, 11, 1833–1863.
5. Dal Pozzolo, A., Caelen, O., Johnson, R. A. y Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE Symposium Series on Computational Intelligence* (IEEE Xplore 7376606).
6. Vickers, A. J. y Elkin, E. B. (2006). Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*, 26(6), 565–574. https://doi.org/10.1177/0272989X06295361
7. Kapoor, S. y Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* (PMC10499856).
8. Kapoor, S. et al. (2024). REFORMS: Consensus-based recommendations for machine-learning-based science. *Science Advances* (PMC11092361).
9. Collins, G. S. et al. (2024). TRIPOD+AI statement. *BMJ*, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
10. Carlisle, B. G. (2022). Analysis of clinical trial registry entry histories using the novel R package cthist. *PLOS ONE*. https://doi.org/10.1371/journal.pone.0270909
11. Razuvayevskaya, O., Lopez, I., Dunham, I. y Ochoa, D. (2024). Genetic factors associated with reasons for clinical trial stoppage. *Nature Genetics*. https://doi.org/10.1038/s41588-024-01854-z
12. Kavalci, E. y Hartshorn, A. (2023). Improving clinical trial design using interpretable machine learning based prediction of early trial termination. *Scientific Reports*. https://doi.org/10.1038/s41598-023-27416-7 (420,268 registros; terminados y retirados como fracaso; XGBoost con AUC de 0.78 en validación cruzada y 0.80 en prueba; SHAP. No es comparable de forma directa con este proyecto).
13. Lundberg, S. M. y Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
14. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
