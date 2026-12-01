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

import argparse
from pathlib import Path
import re
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score
from augurium import config as cfg
from augurium import evaluacion as ev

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


def ejecutar_flujo_arbitraje(
    sufijo: str = "",
    dir_etiquetado: Path = DIR_ETIQUETADO,
    dir_reportes: Path = cfg.REPORTES,
    ruta_cohorte_oro: Path | None = None,
) -> dict:
    """Ejecuta de punta a punta la validación y arbitraje ciego del Análisis 2 (`S1-1`).

    - Si hay desacuerdos entre Magno e Ibrahim y aún no existe `desacuerdos{sufijo}.csv`,
      genera la plantilla ciega (sin exponer la predicción de las reglas) con columna `consenso` vacía.
    - Si `desacuerdos{sufijo}.csv` ya tiene todas las decisiones `0`/`1`, calcula kappa, precisión
      y sensibilidad, guarda los reportes en `dir_reportes` y, si las reglas son aceptadas y existe
      `tabla_replicacion.parquet`, fija `particiones_analisis2.parquet`.
    """
    a = pd.read_csv(dir_etiquetado / f"muestra{sufijo}_magno.csv")
    b = pd.read_csv(dir_etiquetado / f"muestra{sufijo}_ibrahim.csv")
    df = a[["nct_id", "why_stopped", "bajo_reclutamiento"]].merge(
        b[["nct_id", "bajo_reclutamiento"]], on="nct_id", suffixes=("_magno", "_ibrahim")
    )
    for col in ("bajo_reclutamiento_magno", "bajo_reclutamiento_ibrahim"):
        es_vacio = df[col].isna() | (df[col].astype("string").str.strip().fillna("") == "")
        faltantes = int(es_vacio.sum())
        if faltantes:
            return {"estado": "anotaciones_incompletas", "columna": col, "faltantes": faltantes}
        df[col] = df[col].astype(int)

    desac = df.loc[
        df["bajo_reclutamiento_magno"] != df["bajo_reclutamiento_ibrahim"],
        ["nct_id", "why_stopped", "bajo_reclutamiento_magno", "bajo_reclutamiento_ibrahim"],
    ].copy()
    ruta_desac = dir_etiquetado / f"desacuerdos{sufijo}.csv"

    serie_consenso: pd.Series | None = None
    if len(desac) > 0:
        if not ruta_desac.exists():
            dir_etiquetado.mkdir(parents=True, exist_ok=True)
            desac.assign(consenso="").to_csv(ruta_desac, index=False)
            parcial = validar_reglas(df)
            return {
                "estado": "pendiente_consenso",
                "kappa": parcial["kappa"],
                "n_desacuerdos": len(desac),
                "ruta_desacuerdos": ruta_desac,
            }

        prev = pd.read_csv(ruta_desac)
        combinado = desac.merge(prev[["nct_id", "consenso"]], on="nct_id", how="left")
        sin_resolver = combinado["consenso"].isna() | (combinado["consenso"].astype("string").str.strip().fillna("") == "")
        if sin_resolver.any():
            combinado.to_csv(ruta_desac, index=False)
            return {
                "estado": "consenso_incompleto",
                "pendientes": int(sin_resolver.sum()),
                "ruta_desacuerdos": ruta_desac,
            }
        serie_consenso = combinado.set_index("nct_id")["consenso"].astype(int)

    res = validar_reglas(df, consenso_desacuerdos=serie_consenso)
    dir_reportes.mkdir(parents=True, exist_ok=True)
    resumen = {k: v for k, v in res.items() if k != "errores_reglas"}
    pd.DataFrame([resumen]).to_csv(dir_reportes / f"validacion_etiquetas_a2{sufijo}.csv", index=False)
    res["errores_reglas"].to_csv(dir_reportes / f"errores_reglas_a2{sufijo}.csv", index=False)

    ruta_oro = ruta_cohorte_oro if ruta_cohorte_oro is not None else (cfg.ORO / "tabla_replicacion.parquet")
    if res["aceptadas"] and ruta_oro.exists():
        cohorte_oro = pd.read_parquet(ruta_oro)
        cohorte_a2 = etiqueta_analisis2(cohorte_oro).sort_values("nct_id").reset_index(drop=True)
        pd.DataFrame([{
            "n_total_a2": len(cohorte_a2),
            "n_positivos_bajo_reclutamiento": int((cohorte_a2["bajo_reclutamiento"] == 1).sum()),
            "n_negativos_completados": int((cohorte_a2["bajo_reclutamiento"] == 0).sum()),
            "excluidos_otro_motivo": cohorte_a2.attrs["excluidos_otro_motivo"],
            "excluidos_sin_motivo": cohorte_a2.attrs["excluidos_sin_motivo"],
        }]).to_csv(dir_reportes / "conteos_analisis2.csv", index=False)

        ruta_part = dir_reportes / "particiones_analisis2.parquet"
        if not ruta_part.exists():
            part = ev.asignar_particiones(cohorte_a2["nct_id"], cohorte_a2["bajo_reclutamiento"])
            part.to_parquet(ruta_part, index=False)

    return {"estado": "validado", **res}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sufijo", default="", help="Sufijo de muestra (p. ej. '_2' para segunda muestra)")
    args = parser.parse_args()
    salida = ejecutar_flujo_arbitraje(sufijo=args.sufijo)
    print({k: (str(v) if isinstance(v, Path) else v) for k, v in salida.items() if k != "errores_reglas"})


if __name__ == "__main__":
    main()
