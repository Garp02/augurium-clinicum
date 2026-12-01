"""Selección de la cohorte de replicación (Análisis 1 y 2) y de la cohorte temporal (Análisis 3).

Criterios, en el orden de la sección 3.3.1 de la propuesta:
  1. overall_status en {Completed, Terminated}
  2. fecha de inicio >= 2000-01-01
  3. fecha de término < 2019-06-01              (solo cohorte de replicación)
  4. país principal entre los 25 con más estudios
  5. palabras clave y descripción detallada registradas

El país principal es el país con más sitios (facilities); en empate, el primero listado
(menor id de facilities). Si un estudio no tiene sitios, se usa el primer país no removido
de la tabla countries; el número de estudios con este respaldo queda en el registro.
"""
from __future__ import annotations

import pandas as pd
from augurium import config as cfg
from augurium.registro import RegistroPasos

# Lectura de la capa bronce
def leer_bronce(tabla: str, columnas: list[str] | None = None) -> pd.DataFrame:
    
    return pd.read_parquet(cfg.BRONCE / f"{tabla}.parquet", columns=columnas)

def cargar_tablas_cohorte() -> dict[str, pd.DataFrame]:
    return {
        "studies": leer_bronce(
            "studies", ["nct_id", "overall_status", "start_date", "completion_date", "study_type", "why_stopped"]
        ),
        "facilities": leer_bronce("facilities", ["id", "nct_id", "country"]),
        "countries": leer_bronce("countries", ["id", "nct_id", "name", "removed"]),
        "keywords": leer_bronce("keywords", ["nct_id", "name"]),
        "detailed_descriptions": leer_bronce("detailed_descriptions", ["nct_id", "description"]),
    }


# Variables auxiliares
def pais_principal(facilities: pd.DataFrame, countries: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un DataFrame (nct_id, pais_principal, fuente_pais)."""
    f = facilities.dropna(subset=["country"])
    conteo = (
        f.groupby(["nct_id", "country"], sort=False)
        .agg(n_sitios=("id", "size"), primer_id=("id", "min"))
        .reset_index()
        .sort_values(["nct_id", "n_sitios", "primer_id"], ascending=[True, False, True])
    )
    por_sitios = conteo.drop_duplicates("nct_id")[["nct_id", "country"]]
    por_sitios = por_sitios.rename(columns={"country": "pais_principal"}).assign(fuente_pais="facilities")

    c = countries[(countries["removed"] != True) & countries["name"].notna()]  # noqa: E712
    respaldo = (
        c[~c["nct_id"].isin(por_sitios["nct_id"])]
        .sort_values(["nct_id", "id"])
        .drop_duplicates("nct_id")[["nct_id", "name"]]
        .rename(columns={"name": "pais_principal"})
        .assign(fuente_pais="countries")
    )
    return pd.concat([por_sitios, respaldo], ignore_index=True)


def _ids_con_texto(df: pd.DataFrame, columna: str) -> set[str]:
    texto = df[columna].astype("string").str.strip()
    return set(df.loc[texto.notna() & (texto != ""), "nct_id"])


def _filtro_paises(df: pd.DataFrame, paises: pd.DataFrame, registro: RegistroPasos) -> tuple[pd.DataFrame, list[str]]:
    df = df.merge(paises, on="nct_id", how="left")
    top = df["pais_principal"].value_counts().head(cfg.NUM_PAISES_PRINCIPALES).index.tolist()
    n_respaldo = int((df["fuente_pais"] == "countries").sum())
    n_sin_pais = int(df["pais_principal"].isna().sum())
    antes = len(df)
    df = df[df["pais_principal"].isin(top)]
    registro.anotar(
        f"4. país principal entre los {cfg.NUM_PAISES_PRINCIPALES} más frecuentes", df, antes, "terminado",
        nota=f"sin país: {n_sin_pais}; país tomado de countries por no tener sitios: {n_respaldo}",
    )
    return df, top


def _filtro_textos(df: pd.DataFrame, t: dict[str, pd.DataFrame], registro: RegistroPasos) -> pd.DataFrame:
    con_kw = _ids_con_texto(t["keywords"], "name")
    con_desc = _ids_con_texto(t["detailed_descriptions"], "description")
    antes = len(df)
    sin_kw = int((~df["nct_id"].isin(con_kw)).sum())
    sin_desc = int((~df["nct_id"].isin(con_desc)).sum())
    df = df[df["nct_id"].isin(con_kw) & df["nct_id"].isin(con_desc)]
    return registro.anotar(
        "5. con palabras clave y descripción detallada", df, antes, "terminado",
        nota=f"sin palabras clave: {sin_kw}; sin descripción detallada: {sin_desc}",
    )


def _estados_finales(studies: pd.DataFrame, registro: RegistroPasos) -> pd.DataFrame:
    s = studies.copy()
    s["start_date"] = pd.to_datetime(s["start_date"])
    s["completion_date"] = pd.to_datetime(s["completion_date"])
    registro.anotar("0. estudios en AACT", s)
    s = s[s["overall_status"].isin([cfg.ESTADO_COMPLETADO, cfg.ESTADO_TERMINADO])].copy()
    s["terminado"] = (s["overall_status"] == cfg.ESTADO_TERMINADO).astype("int8")
    return registro.anotar("1. estado Completed o Terminated", s, columna_objetivo="terminado")


# Cohortes
def seleccionar_cohorte_replicacion(t: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, RegistroPasos]:
    t = t or cargar_tablas_cohorte()
    reg = RegistroPasos("cohorte_replicacion")
    s = _estados_finales(t["studies"], reg)

    antes = len(s)
    s = s[s["start_date"] >= pd.Timestamp(cfg.FECHA_INICIO_MINIMA)]
    reg.anotar("2. inicio en 2000 o posterior", s, antes, "terminado", nota="sin fecha de inicio se excluyen")

    antes = len(s)
    sin_termino = int(s["completion_date"].isna().sum())
    s = s[s["completion_date"] < pd.Timestamp(cfg.FECHA_TERMINO_LIMITE)]
    reg.anotar("3. término anterior al 2019-06-01", s, antes, "terminado",
               nota=f"sin fecha de término: {sin_termino}")

    s, top = _filtro_paises(s, pais_principal(t["facilities"], t["countries"]), reg)
    s = _filtro_textos(s, t, reg)
    s.attrs["paises_principales"] = top
    return s.reset_index(drop=True), reg


def seleccionar_cohorte_temporal(t: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, RegistroPasos, dict]:
    """Cohorte del Análisis 3: criterios 1, 2, 4 y 5; inicio 2000-2017; columna `conjunto`."""
    t = t or cargar_tablas_cohorte()
    reg = RegistroPasos("cohorte_temporal")

    estudios = t["studies"].copy()
    estudios["start_date"] = pd.to_datetime(estudios["start_date"])
    anio = estudios["start_date"].dt.year
    en_prueba = anio.between(cfg.ANIO_ENTRENAMIENTO_FIN + 1, cfg.ANIO_TEMPORAL_FIN)
    info = {
        "estudios_2013_2017_sin_estado_final": int(
            (en_prueba & estudios["overall_status"].isin(cfg.ESTADOS_NO_FINALES)).sum()
        )
    }

    s = _estados_finales(t["studies"], reg)
    antes = len(s)
    s = s[s["start_date"].dt.year.between(cfg.ANIO_TEMPORAL_INICIO, cfg.ANIO_TEMPORAL_FIN)]
    reg.anotar(f"2. inicio entre {cfg.ANIO_TEMPORAL_INICIO} y {cfg.ANIO_TEMPORAL_FIN}", s, antes, "terminado")

    s, top = _filtro_paises(s, pais_principal(t["facilities"], t["countries"]), reg)
    s = _filtro_textos(s, t, reg)
    s = s.assign(
        conjunto=lambda d: (d["start_date"].dt.year <= cfg.ANIO_ENTRENAMIENTO_FIN).map(
            {True: "entrenamiento", False: "prueba"}
        )
    )
    s = s.sort_values("nct_id").reset_index(drop=True)
    s.attrs["paises_principales"] = top

    return s, reg, info


def comparar_con_referencia(cohorte: pd.DataFrame) -> dict:
    """Criterio de equivalencia del hito 1: tamaño < 10 % y proporción < 1.5 puntos."""
    n = len(cohorte)
    prop = float(cohorte["terminado"].mean())
    dif_tam = abs(n - cfg.REF_N_ESTUDIOS) / cfg.REF_N_ESTUDIOS
    dif_prop = abs(prop - cfg.REF_PROP_TERMINADOS)
    
    return {
        "n_estudios": n,
        "n_referencia": cfg.REF_N_ESTUDIOS,
        "diferencia_relativa_tamanio": round(dif_tam, 4),
        "prop_terminados": round(prop, 4),
        "prop_referencia": cfg.REF_PROP_TERMINADOS,
        "diferencia_puntos_porcentuales": round(100 * dif_prop, 2),
        "equivalente": bool(dif_tam < cfg.TOLERANCIA_TAMANIO and dif_prop < cfg.TOLERANCIA_PROPORCION),
    }