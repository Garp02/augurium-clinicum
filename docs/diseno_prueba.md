# Registro del diseño de la prueba

## Cohortes

| Cohorte | Uso | Criterios | Implementación |
|---|---|---|---|
| Replicación | Análisis 1 y 2 | 1) Completed/Terminated; 2) inicio ≥ 2000-01-01; 3) término < 2019-06-01; 4) país principal en el top 25; 5) con palabras clave y descripción detallada | `cohorte.seleccionar_cohorte_replicacion` |
| Temporal | Análisis 3 | Criterios 1, 2, 4 y 5; inicio 2000–2017; entrenamiento 2000–2012, prueba 2013–2017 | `cohorte.seleccionar_cohorte_temporal` |

Equivalencia con la referencia (68 999 estudios, 11.46 % terminados): diferencia de tamaño
< 10 % y diferencia de proporción $< 1.5$ puntos porcentuales (`cohorte.comparar_con_referencia`).

## Etiquetas

- **Análisis 1 y 3:** `terminado = 1` si `overall_status = TERMINATED`, `0` si `COMPLETED`.
- **Análisis 2:** `bajo_reclutamiento = 1` si es terminado y `why_stopped` coincide con las reglas
  de `etiquetas.TERMINOS_BAJO_RECLUTAMIENTO`; `0` si es completado; el resto se excluye.
  Reglas aceptadas si $\kappa \geq 0.80$, precisión $\geq 0.90$ y sensibilidad $\geq 0.85$ frente al consenso
  en una muestra de 400 terminados con motivo.

## Particiones

- Validación cruzada estratificada de 5 particiones por 5 repeticiones, semillas 0–4 (25 pares).
- Los estudios se ordenan por `nct_id` antes de asignar particiones.
- La asignación se guarda en `reportes/particiones_replicacion.parquet` (`evaluacion.asignar_particiones`).
- Hiperparámetros: búsqueda aleatoria de 20 configuraciones con CV estratificada de 3
  particiones dentro del entrenamiento de la partición (rep 0, fold 0); se fijan para las 25.
  Mismo presupuesto para todos los modelos.
- Todo ajuste dependiente de datos (TF-IDF, Doc2Vec, estandarización, imputación, PCA) ocurre
  dentro de cada partición de entrenamiento.

## Modelos

| Id | Descripción |
|---|---|
| M0 | Por algoritmo (MLP 100 neuronas, RF 1000 árboles, XGBoost, regresión logística): 10 modelos sobre submuestras 1:1, promedio de probabilidades; 640 variables; umbral 0.5 |
| A0 | Ensamble XGBoost de M0 |
| A1 | A0 con aprendizaje sensible al costo (`scale_pos_weight = n_completados / n_terminados`) en lugar de submuestreo |
| A2 | A1 + variables adicionales |
| A3 = M1 | A2 + representaciones PubMedBERT (PCA a 100 componentes); umbral que maximiza F1 en validación interna |

## Métricas y criterio de éxito

- **Hipótesis principal única (D9):** `A3 (M1)` supera a `A0` (ensamble XGBoost de M0) en **AUC-ROC** en el **Análisis 1**.
- **Comparaciones secundarias y multiplicidad:** las demás comparaciones (`AUC-PR`, exactitud balanceada, F1, `lift_20` y escalones intermedios `A0→A1→A2→A3`) se reportan con **corrección de Holm** sobre los valores *p*.
- Principales: **AUC-ROC** y **AUC-PR** (`average_precision_score`). Secundarias: exactitud balanceada y F1 de la clase terminado. Negocio: **lift en el 20 % superior**.
- **M1 supera a M0** en una métrica si la diferencia media en las 25 particiones es positiva y su IC al 95 % con la prueba t corregida de Nadeau y Bengio (factor 1/25 + 0.25) no incluye el cero (`evaluacion.comparar_modelos`).
- **Éxito de negocio (D8):** **éxito** si la estimación puntual de `lift_20 ≥ 2.0` en el conjunto de prueba temporal del Análisis 3; **éxito robusto** si además el límite inferior del IC al 95 % (bootstrap percentil estratificado, 1000 remuestreos) es `≥ 2.0`.
- **Variables prohibidas en TODOS los análisis (H11, H12):** `enrollment`, `enrollment_type`, `enrollment_por_sitio`, `completion_date`, `completion_date_type`, `primary_completion_date`, `primary_completion_date_type`, `duracion_planeada_dias`, `actual_duration`, `fechas_inconsistentes`, `primary_completion_inconsistente`, `why_stopped`, `last_known_status`, `limitations_and_caveats`, `results_first_*`, `were_results_reported`, `months_to_report_results`, `number_of_sae_subjects`, `number_of_nsae_subjects`, `facility_status`.
- **Ajuste de hiperparámetros (D6):** conjunto de ajuste estratificado del **10 %** excluido de las 25 particiones de evaluación.
- **Instantánea oficial (D1):** extracción AACT `2026-11-30T19:28:50`, verificada mediante SHA-256 contra `reportes/manifiesto_bronce.json`.
- Referencia externa: AUC-ROC publicado 0.730.
