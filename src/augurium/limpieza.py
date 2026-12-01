"""Capa plata: cada tabla de la capa bronce, limpia y con tipos de dato correctos (sección 3.3.2).

Operaciones, en este orden, sobre cada tabla:
  1. Tipos: fechas a datetime64, enteros a Int64, lógicos a boolean y textos a string.
  2. Textos: se quitan espacios en los extremos y las cadenas vacías pasan a faltante.
  3. Categorías: valores homologados (mayúsculas, separadores como "_"); el texto "NA" de AACT
     pasa a NOT_APPLICABLE y los faltantes a la categoría propia MISSING.
  4. Edades (eligibilities): minimum_age y maximum_age pasan de texto ("18 Years") a años.
     Los faltantes numéricos se conservan como faltantes (XGBoost los procesa de forma nativa;
     la imputación por mediana se hace dentro de cada partición de entrenamiento).

Ninguna operación elimina renglones; para cada una se registra el número de renglones antes y
después y el número de valores modificados en `reportes/conteos_limpieza.csv`.

Además, el módulo cuantifica el vocabulario de terminación en los textos (fuga de información,
sección 3.2.4) y ofrece la función que lo elimina para el conjunto libre de fuga del Análisis 3.

Uso: python -m augurium.limpieza [tablas ...]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd
import pyarrow as pa

from augurium import config as cfg
from augurium.registro import RegistroPasos

# Columnas categóricas por tabla. Los demás textos (títulos, nombres, descripciones, países)
# solo se recortan, sin homologar.
CATEGORICAS: dict[str, list[str]] = {
    "studies": [
        "study_first_posted_date_type", "results_first_posted_date_type",
        "disposition_first_posted_date_type", "last_update_posted_date_type", "start_date_type",
        "completion_date_type", "primary_completion_date_type", "study_type", "overall_status",
        "last_known_status", "phase", "enrollment_type", "source_class", "biospec_retention",
        "plan_to_share_ipd", "expanded_access_status_for_nctid",
    ],
    "eligibilities": ["sampling_method", "gender"],
    "designs": [
        "allocation", "intervention_model", "observational_model", "primary_purpose",
        "time_perspective", "masking",
    ],
    "facilities": ["status"],
    "sponsors": ["agency_class", "lead_or_collaborator"],
    "overall_officials": ["role"],
    "responsible_parties": ["responsible_party_type"],
    "interventions": ["intervention_type"],
    "design_groups": ["group_type"],
    "design_outcomes": ["outcome_type"],
    "browse_conditions": ["mesh_type"],
    "calculated_values": ["minimum_age_unit", "maximum_age_unit"],
}
EDADES = ["minimum_age", "maximum_age"]  # en eligibilities
PATRON_EDAD = re.compile(r"^\s*(?P<valor>\d+(?:\.\d+)?)\s+(?P<unidad>[A-Za-z]+?)s?\s*$")


# --------------------------------------------------------------------------------------
# Operaciones sobre columnas
# --------------------------------------------------------------------------------------
def convertir_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas con tipo de Arrow (lectura con dtype_backend="pyarrow") a tipos de pandas."""
    salida = {}
    for col, serie in df.items():
        tipo = serie.dtype.pyarrow_dtype if isinstance(serie.dtype, pd.ArrowDtype) else None
        if tipo is None:
            salida[col] = serie
        elif pa.types.is_date(tipo) or pa.types.is_timestamp(tipo):
            salida[col] = serie.astype("datetime64[ns]")
        elif pa.types.is_boolean(tipo):
            salida[col] = serie.astype("boolean")
        elif pa.types.is_integer(tipo):
            salida[col] = serie.astype("Int64")
        elif pa.types.is_floating(tipo):
            salida[col] = serie.astype("Float64")
        elif pa.types.is_string(tipo) or pa.types.is_large_string(tipo):
            salida[col] = serie.astype("string[pyarrow]")
        else:
            salida[col] = serie
    return pd.DataFrame(salida, index=df.index)


def limpiar_texto(serie: pd.Series) -> pd.Series:
    """Quita espacios en los extremos; las cadenas vacías pasan a faltante."""
    s = serie.astype("string[pyarrow]").str.strip()
    return s.mask((s == "").fillna(False))


def homologar_categoria(serie: pd.Series) -> pd.Series:
    """Mayúsculas y separadores como "_"; "NA" -> NOT_APPLICABLE; faltante -> MISSING."""
    s = limpiar_texto(serie).str.upper().str.replace(r"[\s/\-]+", "_", regex=True)
    s = s.mask((s == "NA").fillna(False), cfg.CATEGORIA_NO_APLICA)
    return s.fillna(cfg.CATEGORIA_FALTANTE)


def edad_en_anios(serie: pd.Series) -> pd.Series:
    """Convierte "18 Years", "6 Months", "1 Week"... a años. Lo que no se reconoce queda faltante."""
    partes = serie.astype("string[pyarrow]").str.extract(PATRON_EDAD)
    unidad = partes["unidad"].str.upper()
    factor = unidad.map(cfg.ANIOS_POR_UNIDAD).astype("Float64")
    return (partes["valor"].astype("Float64") * factor).rename(serie.name)


def _n_cambios(antes: pd.Series, despues: pd.Series) -> int:
    a = antes.astype("string[pyarrow]")
    d = despues.astype("string[pyarrow]")
    distinto = (a != d).fillna(False) | (a.isna() != d.isna())
    return int(distinto.sum())


# --------------------------------------------------------------------------------------
# Limpieza de una tabla
# --------------------------------------------------------------------------------------
def leer_bronce(tabla: str) -> pd.DataFrame:
    return pd.read_parquet(cfg.BRONCE / f"{tabla}.parquet", dtype_backend="pyarrow")


def limpiar_tabla(tabla: str, df: pd.DataFrame, registro: RegistroPasos) -> pd.DataFrame:
    n = len(df)
    df = convertir_tipos(df)
    registro.anotar(f"{tabla}: tipos de dato", df, n, nota=f"{df.shape[1]} columnas")

    categoricas = [c for c in CATEGORICAS.get(tabla, []) if c in df]
    textos = [c for c in df.columns
              if c != "nct_id" and c not in categoricas and c not in (EDADES if tabla == "eligibilities" else [])
              and df[c].dtype == "string"]
    cambios = 0
    for col in textos:
        nueva = limpiar_texto(df[col])
        cambios += _n_cambios(df[col], nueva)
        df[col] = nueva
    registro.anotar(f"{tabla}: recorte de textos y vacíos a faltante", df, n,
                    nota=f"{len(textos)} columnas; valores modificados: {cambios}")

    for col in categoricas:
        antes = df[col]
        nueva = homologar_categoria(antes)
        n_faltantes = int(antes.isna().sum() + (limpiar_texto(antes).isna() & antes.notna()).sum())
        n_no_aplica = int((nueva == cfg.CATEGORIA_NO_APLICA).sum())
        cambios = _n_cambios(antes, nueva) - n_faltantes - n_no_aplica
        df[col] = nueva
        registro.anotar(
            f"{tabla}.{col}: homologación de categorías", df, n,
            nota=f"a {cfg.CATEGORIA_FALTANTE}: {n_faltantes}; a {cfg.CATEGORIA_NO_APLICA}: {n_no_aplica}; "
                 f"otros valores reescritos: {cambios}; categorías: {df[col].nunique()}",
        )

    if tabla == "eligibilities":
        for col in EDADES:
            texto = df[col]
            anios = edad_en_anios(texto)
            no_reconocidas = int((texto.notna() & anios.isna()).sum())
            df[col] = anios
            registro.anotar(f"{tabla}.{col}: edad a años", df, n,
                            nota=f"convertidas: {int(anios.notna().sum())}; faltantes: {int(texto.isna().sum())}; "
                                 f"no reconocidas: {no_reconocidas}")
        df["edades_inconsistentes"] = (df["minimum_age"] > df["maximum_age"]).fillna(False).astype("boolean")
        registro.anotar(f"{tabla}: indicador de edad mínima mayor a máxima", df, n,
                        nota=f"estudios marcados: {int(df['edades_inconsistentes'].sum())} (se conservan)")

    if tabla == "studies":
        df["fechas_inconsistentes"] = (df["completion_date"] < df["start_date"]).fillna(False).astype("boolean")
        registro.anotar(f"{tabla}: indicador de término anterior al inicio", df, n,
                        nota=f"estudios marcados: {int(df['fechas_inconsistentes'].sum())} (se conservan)")
        if "primary_completion_date" in df:
            df["primary_completion_inconsistente"] = (
                df["primary_completion_date"] < df["start_date"]
            ).fillna(False).astype("boolean")
            registro.anotar(
                f"{tabla}: indicador de término primario anterior al inicio", df, n,
                nota=f"estudios marcados: {int(df['primary_completion_inconsistente'].sum())} (se conservan)",
            )

    if len(df) != n:
        raise AssertionError(f"La limpieza de {tabla} cambió el número de renglones ({n} -> {len(df)})")
    return df


def verificar_edades(eligibilities: pd.DataFrame, calculated_values: pd.DataFrame) -> pd.DataFrame:
    """Compara las edades convertidas con las que calcula AACT (calculated_values)."""
    cv = calculated_values.set_index("nct_id")
    el = eligibilities.set_index("nct_id")
    filas = []
    for col in EDADES:
        unidad = cv[f"{col}_unit"].map(cfg.ANIOS_POR_UNIDAD).astype("Float64")
        ref = (cv[f"{col}_num"].astype("Float64") * unidad).reindex(el.index)
        propia = el[col]
        ambas = propia.notna() & ref.notna()
        difieren = ambas & ((propia - ref).abs() > 1e-6)
        filas.append({
            "columna": col,
            "con_valor_propio": int(propia.notna().sum()),
            "con_valor_aact": int(ref.notna().sum()),
            "solo_propio": int((propia.notna() & ref.isna()).sum()),
            "solo_aact": int((propia.isna() & ref.notna()).sum()),
            "difieren": int(difieren.sum()),
        })
    return pd.DataFrame(filas)


def construir_plata(tablas: list[str] | None = None) -> RegistroPasos:
    tablas = tablas or cfg.TABLAS_AACT
    cfg.PLATA.mkdir(parents=True, exist_ok=True)
    registro = RegistroPasos("limpieza")
    ruta_manifiesto = cfg.PLATA / "manifiesto.json"
    manifiesto = json.loads(ruta_manifiesto.read_text()) if ruta_manifiesto.exists() else {"tablas": {}}

    for tabla in tablas:
        df = limpiar_tabla(tabla, leer_bronce(tabla), registro)
        df.to_parquet(cfg.PLATA / f"{tabla}.parquet", index=False)
        manifiesto["tablas"][tabla] = {"renglones": len(df), "columnas": df.shape[1]}
        print(f"{tabla:<24} {len(df):>10,} renglones  {df.shape[1]:>3} col", flush=True)
        del df

    manifiesto["fecha_limpieza_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ruta_manifiesto.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False))
    registro.guardar()

    if (cfg.PLATA / "eligibilities.parquet").exists() and (cfg.PLATA / "calculated_values.parquet").exists():
        verificar_edades(leer_plata("eligibilities", ["nct_id", *EDADES]),
                         leer_plata("calculated_values", ["nct_id", "minimum_age_num", "minimum_age_unit",
                                                          "maximum_age_num", "maximum_age_unit"])
                         ).to_csv(cfg.REPORTES / "verificacion_edades.csv", index=False)
    return registro


def leer_plata(tabla: str, columnas: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(cfg.PLATA / f"{tabla}.parquet", columns=columnas)


# --------------------------------------------------------------------------------------
# Vocabulario de terminación en los textos (fuga de información)
# --------------------------------------------------------------------------------------
PATRON_VOCABULARIO_TERMINACION = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in cfg.VOCABULARIO_TERMINACION) + r")\b", re.IGNORECASE
)
# why_stopped que remite a otro campo del registro (p. ej. "See termination reason in detailed description")
PATRON_REMITE_A_DESCRIPCION = re.compile(r"\bsee\b.*\bdescription\b", re.IGNORECASE)

# Textos que usan las representaciones (Doc2Vec, TF-IDF, PubMedBERT): (tabla, columna)
TEXTOS_MODELO = {
    "descripcion_detallada": ("detailed_descriptions", "description"),
    "resumen_breve": ("brief_summaries", "description"),
    "palabras_clave": ("keywords", "name"),
    "criterios_elegibilidad": ("eligibilities", "criteria"),
    "titulo_breve": ("studies", "brief_title"),
    "titulo_oficial": ("studies", "official_title"),
}


def contiene_vocabulario_terminacion(texto: pd.Series) -> pd.Series:
    return texto.astype("string").str.contains(PATRON_VOCABULARIO_TERMINACION, na=False)


def quitar_vocabulario_terminacion(texto: pd.Series, quitar_oracion: bool = False) -> pd.Series:
    """Elimina los términos de cfg.VOCABULARIO_TERMINACION (conjunto libre de fuga, Análisis 3).

    Si `quitar_oracion=True`, elimina la oración completa que contiene el término para reducir
    fuga contextual en modelos como PubMedBERT.
    """
    s = texto.astype("string")
    if quitar_oracion:
        def _filtrar_oraciones(val: object) -> object:
            if pd.isna(val):
                return pd.NA
            oraciones = re.split(r"(?<=[.!?])\s+|\n+", str(val))
            limpias = [o for o in oraciones if o and not PATRON_VOCABULARIO_TERMINACION.search(o)]
            return " ".join(limpias).strip()

        return s.map(_filtrar_oraciones).astype("string")
    s = s.str.replace(PATRON_VOCABULARIO_TERMINACION, " ", regex=True)
    return s.str.replace(r"\s{2,}", " ", regex=True).str.strip()


def cuantificar_vocabulario_terminacion(cohorte: pd.DataFrame) -> pd.DataFrame:
    """Estudios de la cohorte con vocabulario de terminación en cada texto, por clase."""
    filas = []
    for nombre, (tabla, col) in TEXTOS_MODELO.items():
        t = leer_plata(tabla, ["nct_id", col])
        t = t[t["nct_id"].isin(cohorte["nct_id"])]
        ids = set(t.loc[contiene_vocabulario_terminacion(t[col]), "nct_id"])
        marca = cohorte["nct_id"].isin(ids)
        filas.append({
            "texto": nombre,
            "estudios": int(marca.sum()),
            "terminados": int((marca & (cohorte["terminado"] == 1)).sum()),
            "completados": int((marca & (cohorte["terminado"] == 0)).sum()),
            "prop_terminados_con_termino": round(float(cohorte.loc[marca, "terminado"].mean()), 4) if marca.any() else None,
            "prop_terminados_cohorte": round(float(cohorte["terminado"].mean()), 4),
        })
    return pd.DataFrame(filas)


def cuantificar_por_termino(cohorte: pd.DataFrame, texto: str = "descripcion_detallada") -> pd.DataFrame:
    """Número de estudios y proporción de terminados para cada término del vocabulario."""
    tabla, col = TEXTOS_MODELO[texto]
    t = leer_plata(tabla, ["nct_id", col]).merge(cohorte[["nct_id", "terminado"]], on="nct_id")
    filas = []
    for termino in cfg.VOCABULARIO_TERMINACION:
        m = t[col].str.contains(rf"\b{re.escape(termino)}\b", case=False, regex=True, na=False)
        filas.append({"texto": texto, "termino": termino, "estudios": int(t.loc[m, "nct_id"].nunique()),
                      "prop_terminados": round(float(t.loc[m, "terminado"].mean()), 4) if m.any() else None})
    return pd.DataFrame(filas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tablas", nargs="*", help="Tablas a limpiar (por omisión, todas)")
    args = parser.parse_args()
    construir_plata(args.tablas or None)


if __name__ == "__main__":
    main()
