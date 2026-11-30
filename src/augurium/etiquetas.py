"""Etiqueta del Análisis 2: terminación por bajo reclutamiento.

Flujo de validación:
  1. `extraer_muestra_validacion` toma 400 estudios terminados con motivo registrado y
     escribe dos plantillas ciegas (sin la etiqueta de las reglas), una por anotador.
  2. Magno e Ibrahim llenan la columna `bajo_reclutamiento` (1/0) de forma independiente.
  3. `validar_reglas` calcula kappa de Cohen entre anotadores, arma la etiqueta de consenso
     (los desacuerdos los resuelve Omar en la columna `consenso` de `desacuerdos.csv`) y
     compara las reglas contra el consenso.
"""

from __future__ import annotations

import re
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score
from augurium import config as cfg

DIR_ETIQUETADO = cfg.RAIZ / "etiquetado"  # versionado: son anotaciones manuales

# Términos de la propuesta. Se usan límites de palabra y variantes morfológicas
# (recruit, recruiting, recruitment; enrollment, enrolment; accrual).
TERMINOS_BAJO_RECLUTAMIENTO = [
    r"accru(?:al|e|ed|ing)",
    r"enroll?(?:ment|ments|ing|ed)?",
    r"recruit(?:ment|ing|ed|s)?",
    r"insufficient (?:number of )?(?:participants|patients|subjects)",
    r"lack of (?:eligible )?(?:patients|participants|subjects)",
    r"low participation",
]
PATRON_BAJO_RECLUTAMIENTO = re.compile(r"\b(?:" + "|".join(TERMINOS_BAJO_RECLUTAMIENTO) + r")\b", re.IGNORECASE)


def es_bajo_reclutamiento(motivo: pd.Series) -> pd.Series:
    """1 si el motivo de terminación coincide con las reglas, 0 si no, NA si no hay motivo."""
    texto = motivo.astype("string").str.strip()
    resultado = texto.str.contains(PATRON_BAJO_RECLUTAMIENTO, na=False).astype("Int8")
    return resultado.mask(texto.isna() | (texto == ""))


def etiqueta_analisis2(cohorte: pd.DataFrame) -> pd.DataFrame:
    """Clase 1: terminados por bajo reclutamiento; clase 0: completados.

    Los terminados por otro motivo o sin motivo quedan fuera; su número se guarda en attrs.
    """
    regla = es_bajo_reclutamiento(cohorte["why_stopped"])
    terminado = cohorte["terminado"] == 1
    positivo = terminado & (regla == 1)
    negativo = ~terminado
    salida = cohorte[positivo | negativo].copy()
    salida["bajo_reclutamiento"] = positivo[positivo | negativo].astype("int8")
    salida.attrs["excluidos_otro_motivo"] = int((terminado & (regla == 0)).sum())
    salida.attrs["excluidos_sin_motivo"] = int((terminado & regla.isna()).sum())
    return salida


# Muestra y validación
def extraer_muestra_validacion(studies: pd.DataFrame, n: int = cfg.TAMANIO_MUESTRA_VALIDACION,
                               semilla: int = cfg.SEMILLA_GLOBAL, excluir: set[str] | None = None,
                               sufijo: str = "") -> pd.DataFrame:
    """Muestra aleatoria de estudios terminados con motivo registrado y plantillas ciegas."""
    t = studies[(studies["overall_status"] == cfg.ESTADO_TERMINADO)]
    t = t[t["why_stopped"].astype("string").str.strip().fillna("") != ""]
    if excluir:
        t = t[~t["nct_id"].isin(excluir)]
    muestra = t.sample(n=n, random_state=semilla)[["nct_id", "why_stopped"]].reset_index(drop=True)

    DIR_ETIQUETADO.mkdir(parents=True, exist_ok=True)
    plantilla = muestra.assign(bajo_reclutamiento="")
    for anotador in ("magno", "ibrahim"):
        destino = DIR_ETIQUETADO / f"muestra{sufijo}_{anotador}.csv"
        if destino.exists():
            raise FileExistsError(f"{destino} ya existe; no se sobrescribe una anotación")
        plantilla.to_csv(destino, index=False)
    muestra.to_csv(DIR_ETIQUETADO / f"muestra{sufijo}.csv", index=False)
    return muestra


def leer_anotaciones(sufijo: str = "") -> pd.DataFrame:
    a = pd.read_csv(DIR_ETIQUETADO / f"muestra{sufijo}_magno.csv")
    b = pd.read_csv(DIR_ETIQUETADO / f"muestra{sufijo}_ibrahim.csv")
    df = a[["nct_id", "why_stopped", "bajo_reclutamiento"]].merge(
        b[["nct_id", "bajo_reclutamiento"]], on="nct_id", suffixes=("_magno", "_ibrahim")
    )
    for c in ("bajo_reclutamiento_magno", "bajo_reclutamiento_ibrahim"):
        if df[c].isna().any():
            raise ValueError(f"Hay renglones sin anotar en {c}")
        df[c] = df[c].astype(int)
    return df


def validar_reglas(anotaciones: pd.DataFrame, consenso_desacuerdos: pd.Series | None = None) -> dict:
    """Kappa entre anotadores y precisión / sensibilidad de las reglas contra el consenso.

    `consenso_desacuerdos`: Serie indexada por nct_id con la decisión de Omar en los
    desacuerdos. Si falta, se devuelven solo el kappa y la lista de desacuerdos.
    """
    a, b = anotaciones["bajo_reclutamiento_magno"], anotaciones["bajo_reclutamiento_ibrahim"]
    kappa = float(cohen_kappa_score(a, b))
    desacuerdos = anotaciones.loc[a != b, ["nct_id", "why_stopped"]]
    resultado = {"kappa": round(kappa, 4), "n": len(anotaciones), "n_desacuerdos": len(desacuerdos)}

    if len(desacuerdos) and consenso_desacuerdos is None:
        resultado["desacuerdos"] = desacuerdos
        return resultado

    consenso = a.copy()
    if len(desacuerdos):
        faltan = set(desacuerdos["nct_id"]) - set(consenso_desacuerdos.index)
        if faltan:
            raise ValueError(f"Faltan {len(faltan)} desacuerdos por resolver")
        mascara = a != b
        consenso[mascara] = anotaciones.loc[mascara, "nct_id"].map(consenso_desacuerdos).astype(int).values

    regla = es_bajo_reclutamiento(anotaciones["why_stopped"]).astype(int)
    precision = float(precision_score(consenso, regla, zero_division=0))
    sensibilidad = float(recall_score(consenso, regla, zero_division=0))
    resultado.update(
        precision_reglas=round(precision, 4),
        sensibilidad_reglas=round(sensibilidad, 4),
        prevalencia_consenso=round(float(consenso.mean()), 4),
        aceptadas=bool(
            kappa >= cfg.KAPPA_MINIMO
            and precision >= cfg.PRECISION_MINIMA_REGLAS
            and sensibilidad >= cfg.SENSIBILIDAD_MINIMA_REGLAS
        ),
    )
    resultado["errores_reglas"] = anotaciones.assign(consenso=consenso.values, regla=regla.values).query(
        "consenso != regla"
    )[["nct_id", "why_stopped", "consenso", "regla"]]
    return resultado
