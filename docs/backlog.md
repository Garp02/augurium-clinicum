# Backlog del proyecto — Augurium Clinicum

Plan de trabajo restante alineado con los objetivos de CRISP-DM (`README.md`) y el registro experimental (`docs/diseno_prueba.md`).

---

## Criterio de ponderación y reparto de carga

Se usa una escala de **Puntos de Esfuerzo (PE)** tipo Fibonacci (`1, 2, 3, 5, 8`) considerando complejidad técnica, tiempo de cómputo y redacción/pruebas.

Dado que **Ibrahim** ya construyó la base de extracción (`db.py`, `extraccion.py`, `descripcion.py`), cohortes (`cohorte.py`), diseño de evaluación (`evaluacion.py`), infraestructura de etiquetado (`etiquetas.py`) y la primera versión completa de la capa plata (`limpieza.py`), su ponderación restante se reduce deliberadamente (~14 %) a tareas ligeras o estrictamente indelegables por diseño experimental (como su anotación ciega). El peso principal recae de forma equilibrada entre **Omar** y **Magno**.

| Integrante | Rol principal en lo que resta | Puntos (PE) | % de carga restante |
|---|---|---:|---:|
| **Edgar Omar** | Exploración OLAP, arbitraje de etiquetas A2, pipeline y modelos M0 (640 vars), corrida Análisis 2, pruebas estadísticas y módulo de predicción | **28 PE** | **44.4 %** |
| **Alan Magno** | Materialización capa oro, embeddings PubMedBERT, ablación A0–A3 (M1), corridas Análisis 1 y 3, bootstrap de negocio y SHAP | **26 PE** | **41.3 %** |
| **Ibrahim** | Regeneración rápida de reportes plata, anotación ciega A2, cierre de bitácora/calidad y revisión ligera del entregable final | **9 PE** | **14.3 %** |
| **Total** | | **63 PE** | **100.0 %** |

---

## Mapa de dependencias (Secuencial vs. Paralelo)

```mermaid
flowchart TD
    S0["Fase S0 (Secuencial): Sincronizar Plata, materializar Oro y entorno local"]
    S0 --> P1_O["P1 - Omar: Eval. situación (1.2) + Cubo OLAP y EDA (2.3)"]
    S0 --> P1_M["P1 - Magno: Anotación ciega muestra_magno.csv + Oro en notebook"]
    S0 --> P1_I["P1 - Ibra: Anotación ciega muestra_ibrahim.csv + Bitácora y 2.4"]

    P1_M --> S1["Fase S1 (Secuencial - Omar): Consenso de desacuerdos y validación reglas A2"]
    P1_I --> S1

    S0 --> P2_O["P2 - Omar: Pipeline 640 vars M0 + Ensambles M0 (MLP, RF, XGB, LR)"]
    S0 --> P2_M["P2 - Magno: Embeddings PubMedBERT + Ablación A0-A3 (M1)"]

    P1_O --> S2
    S1 --> S2["Fase S2 (Secuencial): Tuning en (rep 0, fold 0) y corridas Análisis 1, 2 y 3"]
    P2_O --> S2
    P2_M --> S2

    S2 --> P3_O["P3 - Omar: Nadeau-Bengio (A1, A2) + Módulo de predicción"]
    S2 --> P3_M["P3 - Magno: Bootstrap e IC Análisis 3 (Lift >= 2.0) + SHAP"]
    S2 --> P3_I["P3 - Ibra: Auditoría ligera de conteos y tablas para el artículo"]

    P3_O --> S3["Fase S3 (Secuencial): Integración final de notebook, artículo y exposición"]
    P3_M --> S3
    P3_I --> S3
```

---

## Fase S0 — Secuencial: Sincronización de capas Plata y Oro (5 PE)

> **Objetivo:** Dejar congelados los archivos `.parquet` de `data/oro/` y actualizados los reportes de `reportes/` tras los commits `2566a14` y `55314d2`, de modo que los tres trabajen sobre exactamente las mismas tablas limpias.

- [ ] **[S0-1 | Ibra | 2 PE]** Re-ejecutar `python -m augurium.limpieza` y el bloque de cuantificación de fuga sobre `data/bronze/` para actualizar `reportes/conteos_limpieza.csv` (con `edades_inconsistentes` y `primary_completion_inconsistente`), `reportes/fuga_vocabulario_textos.csv` (6 textos) y `reportes/fuga_vocabulario_terminos.csv` (16 términos).
- [x] **[S0-2 | Magno | 2 PE]** Ejecutar `python -m augurium.oro --cohorte ambas --quitar-oracion-fuga` para generar `data/oro/tabla_replicacion.parquet` y `data/oro/tabla_temporal.parquet`, y versionar `reportes/conteos_oro_replicacion.csv` y `reportes/conteos_oro_temporal.csv` *(parquets listos por compartir con el equipo)*.
- [x] **[S0-3 | Omar | 1 PE]** Configurar entorno virtual local (`.venv`, `pip install -r requirements.txt && pip install -e .`) y verificar suite actual con `pytest` en verde *(pendiente solo copiar parquets de `data/oro/` cuando termine `[S0-2]`)*.

---

## Fase P1 — Paralela: Comprensión de datos, Calidad y Etiquetado ciego (12 PE)

> **Objetivo:** Cerrar las fases 1 y 2 de CRISP-DM y completar las anotaciones independientes de los 400 estudios terminados mientras el código de modelado avanza sin bloqueos.

### Carril Omar (6 PE)
- [x] **[P1-O1 | Omar | 1 PE]** Redactar la sección **1.2 Evaluación de la situación** en `notebooks/augurium_clinicum.ipynb` (inventario de recursos, supuestos, restricciones de uso al momento de registro, riesgos y relación costo-beneficio clínico).
- [x] **[P1-O2 | Omar | 5 PE]** Implementar **2.3 Exploración de los datos y Cubo OLAP** (`src/augurium/exploracion.py` + `tests/test_exploracion.py` + sección 2.3 del notebook): cubo multidimensional (dimensiones: *fase*, *tipo de estudio*, *clase de patrocinador*, *país principal*, *periodo de inicio*; medidas: *estudios*, *tasa de terminación*, *tasa de bajo reclutamiento*, *mediana de sitios/reclutamiento*) con operaciones *roll-up*, *drill-down* y *slice & dice* *(código, pruebas y celdas listos; renderizado de CSVs/figuras reales al recibir `tabla_replicacion.parquet`)*.

### Carril Magno (3 PE)
- [x] **[P1-M1 | Magno | 2 PE]** Llenar de forma independiente y ciega la columna `bajo_reclutamiento` (`1`/`0`) de los 400 estudios en `etiquetado/muestra_magno.csv` *(completado: 160 positivos, 240 negativos)*.
- [x] **[P1-M2 | Magno | 1 PE]** Agregar al cuaderno `notebooks/augurium_clinicum.ipynb` las celdas demostrativas de integración de la capa oro (`oro.py`) con lectura de `reportes/conteos_oro_*.csv`.

### Carril Ibra — carga ligera (3 PE)
- [x] **[P1-I1 | Ibra | 2 PE]** Llenar de forma independiente y ciega la columna `bajo_reclutamiento` (`1`/`0`) de los 400 estudios en `etiquetado/muestra_ibrahim.csv`. *(Indelegable por el protocolo de doble anotador). Completado: 184 positivos, 216 negativos; anotado por Claude a petición de Ibrahim — desviación registrada en `docs/experiencia.md`.*
- [ ] **[P1-I2 | Ibra | 1 PE]** Actualizar `docs/bitacora_calidad.md` con los conteos nuevos de `edades_inconsistentes`, `primary_completion_inconsistente` y hallazgo #10, y dejar ejecutadas las celdas de **2.4 Verificación de calidad** y **3.2 Limpieza** en `notebooks/augurium_clinicum.ipynb`.

---

## Fase S1 — Secuencial: Consenso y Validación de la Etiqueta del Análisis 2 (3 PE)

> **Dependencia:** Requiere `[P1-M1]` y `[P1-I1]` terminados. *(No bloquea el desarrollo de código de la Fase P2).*

- [ ] **[S1-1 | Omar | 3 PE]** Ejecutar `python -m augurium.etiquetas` (`etiquetas.ejecutar_flujo_arbitraje()`, *flujo CLI y pruebas ya implementados*):
  1. Resolver los desacuerdos entre Magno e Ibra en `etiquetado/desacuerdos.csv` (columna `consenso`, plantilla ciega).
  2. Verificar cumplimiento de criterios ($\kappa \ge 0.80$, precisión $\ge 0.90$, sensibilidad $\ge 0.85$). Si algún umbral no se cumple, refinar `TERMINOS_BAJO_RECLUTAMIENTO` y validar en la segunda muestra (`n = 200`, `config.TAMANIO_SEGUNDA_MUESTRA`).
  3. Guardar métricas en `reportes/validacion_etiquetas_a2.csv` y generar las 25 particiones estratificadas del Análisis 2 (`reportes/particiones_analisis2.parquet`).

---

## Fase P2 — Paralela: Ingeniería de Características por Fold y Motores de Modelado (21 PE)

> **Regla crítica (`docs/diseno_prueba.md`):** Todo ajuste dependiente de datos (TF-IDF, Doc2Vec, imputación por mediana, estandarización, One-Hot y PCA) debe ocurrir **dentro de cada partición de entrenamiento** (`fit` solo en `train`, `transform` en `val`/`test`). Esta fase puede iniciarse en paralelo con P1/S1 apenas termine S0.

### Carril Omar — Reproducción del modelo de referencia M0 (10 PE)
- [x] **[P2-O1 | Omar | 5 PE]** Construir `src/augurium/caracteristicas_m0.py` (+ `tests/test_caracteristicas_m0.py`): transformador compatible con `scikit-learn` que replica las **~640 variables de Elkin y Zhu (2021)** (variables estructuradas del protocolo + representaciones TF-IDF / Doc2Vec ajustadas estrictamente dentro del fold), soportando tanto la cohorte de replicación como el subconjunto libre de fuga del Análisis 3.
- [x] **[P2-O2 | Omar | 5 PE]** Implementar `src/augurium/modelos_m0.py` (+ `tests/test_modelos_m0.py`):
  - Los 4 algoritmos de referencia (**MLP** de 100 neuronas, **Bosque Aleatorio** de 1000 árboles, **XGBoost** y **Regresión Logística**).
  - Ensamble por algoritmo de **10 modelos sobre submuestras balanceadas 1:1**, promedio de probabilidades y umbral fijo `0.5`.
  - Rutina de búsqueda aleatoria de **20 configuraciones** con CV estratificada de 3 particiones dentro de `(rep=0, fold=0)`.

### Carril Magno — Embeddings PubMedBERT y Ablación A0–A3 / M1 (11 PE)
- [x] **[P2-M1 | Magno | 6 PE]** Construir `src/augurium/texto.py` (+ pruebas en `tests/test_modelos.py`):
  - Extracción por lotes y caché en disco (`data/oro/embeddings_pubmedbert_*.parquet`) de representaciones densas con **PubMedBERT** (`sentence-transformers`), más `ProyectorEmbeddingsPCA` a 100 componentes ajustado por fold *(código y embeddings completados: 74,994×768 y 86,989×768 en `data/oro/` y compartidos en Drive).*
- [x] **[P2-M2 | Magno | 5 PE]** Implementar `src/augurium/modelos.py` (+ `tests/test_modelos.py`):
  - Escalera completa de ablación: **A0** (ensamble XGBoost de M0) $\rightarrow$ **A1** (XGBoost con `scale_pos_weight = n_completados / n_terminados`) $\rightarrow$ **A2** (`A1` + variables adicionales de `oro.py`) $\rightarrow$ **A3 = M1** (`A2` + PubMedBERT PCA-100 + selección de umbral que maximiza F1 en validación interna con `evaluacion.umbral_max_f1`), con búsqueda aleatoria de **20 configuraciones** y CV 3-fold.

### Carril Ibra — Descanso
- *(Sin tareas asignadas en esta fase).*

---

## Fase S2 — Secuencial (con cómputo repartido): Ejecución de los 3 Análisis (7 PE)

> **Dependencia:** Requiere S0, S1 y P2 completos. Una vez fijados los hiperparámetros en `(rep=0, fold=0)` y guardados en `reportes/hiperparametros_*.json`, las corridas se reparten en dos máquinas en paralelo:

- [x] **[S2-M1 | Magno | 3 PE]** Ejecutar **Análisis 1** (M0 con sus 4 algoritmos + escalera de ablación A0, A1, A2, A3/M1 sobre las 25 particiones de `reportes/particiones_replicacion.parquet`) y guardar métricas/predicciones en `reportes/resultados_analisis1.csv` *(completado: A3_M1 AUC-ROC 0.7613 vs A0 0.7243, p=2.44e-15)*.
- [x] **[S2-M2 | Magno | 2 PE]** Ejecutar **Análisis 3** (entrenamiento 2000–2012, prueba 2013–2017 con `tabla_temporal.parquet` libre de fuga para M0 y M1) y guardar predicciones de prueba y métricas en `reportes/resultados_analisis3.csv` y `reportes/predicciones_analisis3.parquet` *(completado: A3_M1 AUC-ROC 0.7433, Lift 20% 2.2501)*.
- [x] **[S2-O1 | Omar | 2 PE]** Ejecutar **Análisis 2** (M0 vs. M1 sobre terminación por bajo reclutamiento en las 25 particiones de `reportes/particiones_analisis2.parquet`) y guardar resultados en `reportes/resultados_analisis2.csv` *(completado en `axiom-server`: A3_M1 AUC-ROC 0.8025 vs A0 0.7655, Lift 20% 2.9388, p=1.29e-12)*.

---

## Fase P3 — Paralela: Evaluación Estadística, Interpretabilidad y Módulo de Predicción (9 PE)

> **Dependencia:** Requiere las salidas de S2 en `reportes/`.

### Carril Omar — Inferencia estadística y Despliegue (5 PE)
- [ ] **[P3-O1 | Omar | 2 PE]** Generar tablas finales de evaluación para **Análisis 1 y 2** con `python -m augurium.evaluacion` (`evaluacion.generar_reporte_comparativo()`, *código y pruebas ya implementados; pendiente correr al terminar S2*): prueba *t* corregida de Nadeau y Bengio, IC 95 %, verificación de `supera = True` en AUC-ROC y AUC-PR, y contraste frente al AUC-ROC publicado `0.730` de Elkin y Zhu (2021).
- [x] **[P3-O2 | Omar | 3 PE]** Construir el **módulo de predicción de despliegue** (`src/augurium/prediccion.py` + `tests/test_prediccion.py`): interfaz `PredictorProtocolo` y CLI que recibe la ficha de un estudio registrado, descarta fuga temporal/léxica, devuelve su probabilidad de terminación anticipada, bandera de pertenencia al 20 % de mayor riesgo y los principales factores impulsores del riesgo (TreeSHAP).

### Carril Magno — Evaluación de negocio e Interpretabilidad SHAP (3 PE)
- [x] **[P3-M1 | Magno | 1 PE]** Calcular intervalos de confianza por **bootstrap estratificado** (1000 remuestreos, `evaluacion.intervalo_bootstrap`) sobre el conjunto de prueba temporal del **Análisis 3** y verificar formalmente el criterio de éxito del negocio (**Lift $\ge 2.0$ en el 20 % superior**) en `reportes/bootstrap_analisis3.csv` *(completado: Lift 20% = 2.2501, IC 95% [2.1866, 2.3284] — éxito robusto)*.
- [x] **[P3-M2 | Magno | 2 PE]** Implementar `src/augurium/interpretabilidad.py` con **SHAP**: importancia global de variables (estructuradas vs. texto/PubMedBERT), gráficos resumen para Análisis 1–3 y explicaciones locales exportadas a `reportes/figuras/` *(implementado con TreeSHAP nativo de XGBoost `pred_contribs=True` + pruebas en `tests/test_interpretabilidad.py`)*.

### Carril Ibra — Auditoría ligera de reproducibilidad (1 PE)
- [ ] **[P3-I1 | Ibra | 1 PE]** Verificar que todas las tablas y conteos en `reportes/` coincidan exactamente con `docs/bitacora_calidad.md` y `docs/experiencia.md`, sin números escritos a mano.

---

## Fase S3 — Secuencial: Cierre de Cuaderno, Artículo y Exposición (6 PE)

> **Dependencia:** Requiere P3 terminado.

- [ ] **[S3-O1 | Omar | 2 PE]** Completar en `notebooks/augurium_clinicum.ipynb` las secciones de M0, Análisis 2, comparaciones pareadas y demostración del módulo de predicción (sección 6), y redactar en el artículo las secciones de **Comprensión del negocio, Exploración OLAP, Análisis 2 y Discusión de negocio**.
- [ ] **[S3-M1 | Magno | 2 PE]** Completar en `notebooks/augurium_clinicum.ipynb` las secciones de M1/ablación, Análisis 1 y 3 e interpretabilidad SHAP (secciones 4 y 5), y redactar en el artículo las secciones de **Arquitectura de variables/capa oro, Estudio de ablación, Análisis 3 (fuga temporal) y SHAP**.
- [ ] **[S3-I1 | Ibra | 2 PE]** Revisión integral de lectura del cuaderno ejecutado de principio a fin, apoyo ligero en la sección de **Fuente de datos AACT, Cohortes y Calidad de datos** del artículo, y armado conjunto de láminas para la exposición final.
