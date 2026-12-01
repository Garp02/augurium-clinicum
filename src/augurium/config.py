"""Configuración central del proyecto: rutas, semillas, criterios y valores de referencia.

Toda constante que aparezca en el artículo debe definirse aquí y no dentro de los cuadernos.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

# --------------------------------------------------------------------------------------
# Rutas (relativas a la raíz del repositorio, para que el proyecto corra en cualquier equipo)
# --------------------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "data"
BRONCE = DATOS / "bronze"  # extracción original de AACT, sin modificaciones
PLATA = DATOS / "plata"  # tablas limpias y con tipos correctos
ORO = DATOS / "oro"  # tabla analítica, un renglón por estudio
REPORTES = RAIZ / "reportes"  # salidas que cita el artículo (conteos, métricas, figuras)
DOCS = RAIZ / "docs"

# --------------------------------------------------------------------------------------
# AACT
# --------------------------------------------------------------------------------------
ESQUEMA_AACT = "ctgov"

# Tablas de la sección 2 de la propuesta. calculated_values se agrega porque AACT ya trae
# edades en años, número de sitios y conteos de desenlaces calculados de forma homogénea.
TABLAS_AACT = [
    "studies",
    "eligibilities",
    "designs",
    "keywords",
    "detailed_descriptions",
    "brief_summaries",
    "facilities",
    "countries",
    "sponsors",
    "overall_officials",
    "responsible_parties",
    "interventions",
    "design_groups",
    "design_outcomes",
    "browse_conditions",
    "calculated_values",
]

# Valores de overall_status en AACT (desde la migración a la API v2 vienen en mayúsculas)
ESTADO_TERMINADO = "TERMINATED"
ESTADO_COMPLETADO = "COMPLETED"
ESTADOS_NO_FINALES = [
    "RECRUITING",
    "NOT_YET_RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "ENROLLING_BY_INVITATION",
    "SUSPENDED",
    "UNKNOWN",
]

# Selección de la cohorte
FECHA_INICIO_MINIMA = date(2000, 1, 1)
FECHA_TERMINO_LIMITE = date(2019, 6, 1) # término estrictamente anterior a esta fecha
NUM_PAISES_PRINCIPALES = 25

# Cohorte temporal del Análisis 3
ANIO_TEMPORAL_INICIO = 2000
ANIO_TEMPORAL_FIN = 2017
ANIO_ENTRENAMIENTO_FIN = 2012  # entrenamiento: 2000-2012; prueba: 2013-2017

# Valores de la referencia (Elkin y Zhu, 2021)
REF_N_ESTUDIOS = 68_999
REF_PROP_TERMINADOS = 0.1146
REF_AUC_ROC = 0.730
REF_EXACTITUD_BALANCEADA = 0.672
REF_F1 = 0.312
TOLERANCIA_TAMANIO = 0.10  # diferencia relativa máxima en tamaño de cohorte
TOLERANCIA_PROPORCION = 0.015  # diferencia máxima (puntos proporcionales) en % terminados

# Diseño de la prueba
N_PARTICIONES = 5
SEMILLAS_REPETICION = (0, 1, 2, 3, 4)
COCIENTE_PRUEBA_ENTRENAMIENTO = 0.25  # 20 % / 80 %
N_CONFIG_BUSQUEDA = 20
N_PARTICIONES_BUSQUEDA = 3
N_BOOTSTRAP = 1000
FRACCION_LIFT = 0.20
LIFT_EXITO_NEGOCIO = 2.0
SEMILLA_GLOBAL = 0

# Etiqueta del Análisis 2
TAMANIO_MUESTRA_VALIDACION = 400
TAMANIO_SEGUNDA_MUESTRA = 200
KAPPA_MINIMO = 0.80
PRECISION_MINIMA_REGLAS = 0.90
SENSIBILIDAD_MINIMA_REGLAS = 0.85

# Limpieza (3.3.2)
CATEGORIA_FALTANTE = "MISSING"  # los faltantes en variables categóricas son una categoría propia
CATEGORIA_NO_APLICA = "NOT_APPLICABLE"  # AACT codifica "no aplica" como el texto "NA"
ANIOS_POR_UNIDAD = {
    "YEAR": 1.0,
    "MONTH": 1 / 12,
    "WEEK": 7 / 365.25,
    "DAY": 1 / 365.25,
    "HOUR": 1 / (365.25 * 24),
    "MINUTE": 1 / (365.25 * 24 * 60),
}

# Vocabulario de terminación que constituye fuga de información en los textos (3.2.4)
VOCABULARIO_TERMINACION = [
    "terminated",
    "terminate",
    "terminating",
    "termination",
    "stopped",
    "stopping",
    "slow accrual",
    "poor accrual",
    "low accrual",
    "insufficient accrual",
    "withdrawn",
    "halted",
    "discontinued",
    "discontinuation",
    "closed early",
    "prematurely",
]

# Columnas con fuga temporal (se actualizan durante o al finalizar el estudio)
# Prohibidas en el conjunto libre de fuga del Análisis 3 (sección 3.3.3).
COLUMNAS_FUGA_TEMPORAL = (
    "enrollment",
    "enrollment_type",
    "enrollment_por_sitio",
    "completion_date",
    "completion_date_type",
    "primary_completion_date",
    "primary_completion_date_type",
    "duracion_planeada_dias",
    "actual_duration",
    "fechas_inconsistentes",
    "primary_completion_inconsistente",
    "why_stopped",
    "last_known_status",
    "limitations_and_caveats",
    "results_first_submitted_date",
    "results_first_posted_date",
    "were_results_reported",
    "months_to_report_results",
    "number_of_sae_subjects",
    "number_of_nsae_subjects",
    "facility_status",
)
