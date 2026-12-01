"""Capa oro: tabla analítica con un renglón por estudio (secciones 3.3.3 y 3.3.4).

Integra las tablas limpias de `data/plata/` sobre la cohorte de replicación (Análisis 1 y 2)
y la cohorte temporal (Análisis 3, libre de fuga):
  1. Agrega todas las tablas 1:n a nivel `nct_id` (facilities, countries, sponsors,
     interventions, design_groups, design_outcomes, browse_conditions, overall_officials,
     keywords).
  2. Une las tablas 1:1 (studies, eligibilities, designs, responsible_parties,
     brief_summaries, detailed_descriptions) verificando 1 renglón por estudio tras cada paso.
  3. Construye variables derivadas (duración planeada, retraso de registro, rango de edad,
     complejidad de criterios de elegibilidad, conteo de enmascarados, densidad por sitio).
  4. Normaliza columnas lógicas nullable a categorías ternarias (TRUE / FALSE / MISSING) para
     compatibilidad con scikit-learn y coherencia con la codificación de la capa plata.
  5. Si `libre_de_fuga=True` (Análisis 3), elimina todas las columnas de
     `cfg.COLUMNAS_FUGA_TEMPORAL` y limpia el vocabulario de terminación en los textos.

Las transformaciones dependientes de datos (TF-IDF, Doc2Vec, imputación de numéricas,
estandarización, PCA sobre embeddings de PubMedBERT) se dejan fuera de esta capa para
ajustarse exclusivamente dentro de cada partición de entrenamiento (docs/diseno_prueba.md).

Uso: python -m augurium.oro [--cohorte replicacion|temporal|ambas]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from augurium import config as cfg
from augurium import limpieza
from augurium.registro import RegistroPasos, verificar_un_renglon_por_estudio

# Columnas requeridas por tabla de capa plata (lectura selectiva para controlar RAM)
COLUMNAS_PLATA: dict[str, list[str]] = {
    "studies": [
        "nct_id", "study_type", "phase", "enrollment", "enrollment_type",
        "number_of_arms", "number_of_groups", "has_dmc", "has_expanded_access",
        "is_fda_regulated_drug", "is_fda_regulated_device", "plan_to_share_ipd",
        "source_class", "study_first_submitted_date", "start_date", "completion_date",
        "brief_title", "official_title", "why_stopped", "fechas_inconsistentes",
    ],
    "eligibilities": [
        "nct_id", "gender", "sampling_method", "minimum_age", "maximum_age",
        "healthy_volunteers", "adult", "child", "older_adult", "criteria",
        "edades_inconsistentes",
    ],
    "designs": [
        "nct_id", "allocation", "intervention_model", "observational_model",
        "primary_purpose", "time_perspective", "masking",
        "subject_masked", "caregiver_masked", "investigator_masked",
        "outcomes_assessor_masked",
    ],
    "responsible_parties": ["nct_id", "responsible_party_type"],
    "brief_summaries": ["nct_id", "description"],
    "detailed_descriptions": ["nct_id", "description"],
    "facilities": ["nct_id", "country"],
    "countries": ["nct_id", "name", "removed"],
    "sponsors": ["nct_id", "agency_class", "lead_or_collaborator"],
    "interventions": ["nct_id", "intervention_type"],
    "design_groups": ["nct_id", "group_type"],
    "design_outcomes": ["nct_id", "outcome_type"],
    "browse_conditions": ["nct_id", "mesh_type"],
    "overall_officials": ["nct_id", "role"],
    "keywords": ["nct_id", "name"],
}

TIPOS_INTERVENCION_PRINCIPALES = (
    "DRUG", "BIOLOGICAL", "DEVICE", "BEHAVIORAL", "PROCEDURE",
    "DIETARY_SUPPLEMENT", "RADIATION", "DIAGNOSTIC_TEST", "OTHER",
)

COLUMNAS_TEXTO_ORO = (
    "texto_titulo_breve",
    "texto_titulo_oficial",
    "texto_resumen_breve",
    "texto_descripcion_detallada",
    "texto_criterios",
    "texto_palabras_clave",
)

_PATRON_EXCLUSION = re.compile(r"exclusion\s+criteria\s*:?", re.IGNORECASE)
_PATRON_INCLUSION = re.compile(r"inclusion\s+criteria\s*:?", re.IGNORECASE)
_PATRON_ITEM_CRITERIO = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+\S")


# --------------------------------------------------------------------------------------
# Utilidades de normalización y complejidad textual
# --------------------------------------------------------------------------------------
def normalizar_booleanos_a_categoria(df: pd.DataFrame, columnas: list[str] | None = None) -> pd.DataFrame:
    """Convierte columnas lógicas nullable a TRUE / FALSE / MISSING (string)."""
    salida = df.copy()
    objetivo = columnas if columnas is not None else [
        c for c in salida.columns
        if pd.api.types.is_bool_dtype(salida[c].dtype)
    ]
    for col in objetivo:
        if col not in salida:
            continue
        s = salida[col].astype("boolean")
        salida[col] = s.map({True: "TRUE", False: "FALSE"}).fillna(cfg.CATEGORIA_FALTANTE).astype("string")
    return salida


def _contar_criterios(texto: object) -> tuple[int, int]:
    """Estima (n_criterios_inclusion, n_criterios_exclusion) a partir del texto de `criteria`."""
    if pd.isna(texto):
        return (0, 0)
    s = str(texto)
    partes = _PATRON_EXCLUSION.split(s, maxsplit=1)
    bloque_inc = _PATRON_INCLUSION.sub("", partes[0], count=1)
    n_inc = len(_PATRON_ITEM_CRITERIO.findall(bloque_inc))
    n_exc = len(_PATRON_ITEM_CRITERIO.findall(partes[1])) if len(partes) > 1 else 0
    return (n_inc, n_exc)


# --------------------------------------------------------------------------------------
# Agregaciones 1:n (un renglón por nct_id)
# --------------------------------------------------------------------------------------
def agregar_facilities(facilities: pd.DataFrame) -> pd.DataFrame:
    """Agregación de `facilities` sin usar `status` (evita fuga temporal)."""
    if facilities.empty:
        return pd.DataFrame(columns=["nct_id", "n_sitios", "n_paises_facilities", "tiene_sitio_eeuu"])
    f = facilities.copy()
    pais = f["country"].astype("string").str.strip()
    f["_es_eeuu"] = (pais == "United States").fillna(False)
    agg = (
        f.groupby("nct_id", sort=False)
        .agg(
            n_sitios=("nct_id", "size"),
            n_paises_facilities=("country", lambda s: int(s.dropna().nunique())),
            tiene_sitio_eeuu=("_es_eeuu", "any"),
        )
        .reset_index()
    )
    agg["n_sitios"] = agg["n_sitios"].astype("Int64")
    agg["n_paises_facilities"] = agg["n_paises_facilities"].astype("Int64")
    agg["tiene_sitio_eeuu"] = agg["tiene_sitio_eeuu"].astype("boolean")
    return agg


def agregar_countries(countries: pd.DataFrame) -> pd.DataFrame:
    """Número de países no removidos en `countries`."""
    if countries.empty:
        return pd.DataFrame(columns=["nct_id", "n_paises"])
    activos = countries[(countries["removed"] != True) & countries["name"].notna()]  # noqa: E712
    agg = activos.groupby("nct_id", sort=False)["name"].nunique().rename("n_paises").reset_index()
    agg["n_paises"] = agg["n_paises"].astype("Int64")
    return agg


def agregar_sponsors(sponsors: pd.DataFrame) -> pd.DataFrame:
    """Clase del patrocinador principal (LEAD) y conteo de colaboradores."""
    cols = [
        "nct_id", "patrocinador_principal_clase", "n_colaboradores",
        "tiene_colaboradores", "es_patrocinio_industria", "es_patrocinio_nih",
    ]
    if sponsors.empty:
        return pd.DataFrame(columns=cols)
    rol = sponsors["lead_or_collaborator"].astype("string").str.upper()
    clase = sponsors["agency_class"].astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)

    leads = (
        sponsors.loc[rol == "LEAD", ["nct_id"]]
        .assign(patrocinador_principal_clase=clase[rol == "LEAD"].values)
        .drop_duplicates("nct_id")
    )
    colabs = (
        sponsors.loc[rol == "COLLABORATOR"]
        .groupby("nct_id", sort=False)
        .size()
        .rename("n_colaboradores")
        .reset_index()
    )
    todos = pd.DataFrame({"nct_id": sponsors["nct_id"].drop_duplicates()})
    out = todos.merge(leads, on="nct_id", how="left").merge(colabs, on="nct_id", how="left")
    out["patrocinador_principal_clase"] = out["patrocinador_principal_clase"].fillna(cfg.CATEGORIA_FALTANTE).astype("string")
    out["n_colaboradores"] = out["n_colaboradores"].fillna(0).astype("Int64")
    out["tiene_colaboradores"] = (out["n_colaboradores"] > 0).astype("boolean")
    out["es_patrocinio_industria"] = (out["patrocinador_principal_clase"] == "INDUSTRY").astype("boolean")
    out["es_patrocinio_nih"] = (out["patrocinador_principal_clase"] == "NIH").astype("boolean")
    return out[cols]


def agregar_interventions(interventions: pd.DataFrame) -> pd.DataFrame:
    """Número total de intervenciones, diversidad de tipos y conteos por tipo principal."""
    cols_tipos = [f"n_interv_{t.lower()}" for t in TIPOS_INTERVENCION_PRINCIPALES]
    if interventions.empty:
        return pd.DataFrame(columns=["nct_id", "n_intervenciones", "n_tipos_intervencion", *cols_tipos])
    tipos = interventions["intervention_type"].astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)
    base = (
        interventions.assign(_tipo=tipos)
        .groupby("nct_id", sort=False)
        .agg(n_intervenciones=("_tipo", "size"), n_tipos_intervencion=("_tipo", "nunique"))
        .reset_index()
    )
    tabla_tipos = (
        pd.crosstab(interventions["nct_id"], tipos)
        .reindex(columns=list(TIPOS_INTERVENCION_PRINCIPALES), fill_value=0)
        .rename(columns={t: f"n_interv_{t.lower()}" for t in TIPOS_INTERVENCION_PRINCIPALES})
        .reset_index()
    )
    out = base.merge(tabla_tipos, on="nct_id", how="left")
    for c in ["n_intervenciones", "n_tipos_intervencion", *cols_tipos]:
        out[c] = out[c].fillna(0).astype("Int64")
    return out


def agregar_design_groups(design_groups: pd.DataFrame) -> pd.DataFrame:
    """Conteo de brazos/grupos de diseño e indicadores de placebo/comparador activo."""
    cols = ["nct_id", "n_grupos_diseno", "tiene_placebo", "tiene_comparador_activo", "tiene_grupo_experimental"]
    if design_groups.empty:
        return pd.DataFrame(columns=cols)
    g = design_groups["group_type"].astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)
    tmp = pd.DataFrame({
        "nct_id": design_groups["nct_id"],
        "_placebo": g == "PLACEBO_COMPARATOR",
        "_activo": g == "ACTIVE_COMPARATOR",
        "_exp": g == "EXPERIMENTAL",
    })
    out = (
        tmp.groupby("nct_id", sort=False)
        .agg(
            n_grupos_diseno=("_placebo", "size"),
            tiene_placebo=("_placebo", "any"),
            tiene_comparador_activo=("_activo", "any"),
            tiene_grupo_experimental=("_exp", "any"),
        )
        .reset_index()
    )
    out["n_grupos_diseno"] = out["n_grupos_diseno"].astype("Int64")
    for c in ("tiene_placebo", "tiene_comparador_activo", "tiene_grupo_experimental"):
        out[c] = out[c].astype("boolean")
    return out[cols]


def agregar_design_outcomes(design_outcomes: pd.DataFrame) -> pd.DataFrame:
    """Conteos de desenlaces totales, primarios, secundarios y otros."""
    cols = ["nct_id", "n_desenlaces_total", "n_desenlaces_primarios", "n_desenlaces_secundarios", "n_desenlaces_otros"]
    if design_outcomes.empty:
        return pd.DataFrame(columns=cols)
    tipo = design_outcomes["outcome_type"].astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)
    ct = (
        pd.crosstab(design_outcomes["nct_id"], tipo)
        .reindex(columns=["PRIMARY", "SECONDARY", "OTHER"], fill_value=0)
        .rename(columns={
            "PRIMARY": "n_desenlaces_primarios",
            "SECONDARY": "n_desenlaces_secundarios",
            "OTHER": "n_desenlaces_otros",
        })
        .reset_index()
    )
    ct["n_desenlaces_total"] = (
        ct["n_desenlaces_primarios"] + ct["n_desenlaces_secundarios"] + ct["n_desenlaces_otros"]
    )
    for c in cols[1:]:
        ct[c] = ct[c].astype("Int64")
    return ct[cols]


def agregar_browse_conditions(browse_conditions: pd.DataFrame) -> pd.DataFrame:
    """Conteo de condiciones MeSH (totales, lista principal y ancestros)."""
    cols = ["nct_id", "n_condiciones_mesh", "n_condiciones_mesh_list", "n_condiciones_mesh_ancestor"]
    if browse_conditions.empty:
        return pd.DataFrame(columns=cols)
    tipo = browse_conditions["mesh_type"].astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)
    ct = (
        pd.crosstab(browse_conditions["nct_id"], tipo)
        .reindex(columns=["MESH_LIST", "MESH_ANCESTOR"], fill_value=0)
        .rename(columns={
            "MESH_LIST": "n_condiciones_mesh_list",
            "MESH_ANCESTOR": "n_condiciones_mesh_ancestor",
        })
        .reset_index()
    )
    tot = browse_conditions.groupby("nct_id", sort=False).size().rename("n_condiciones_mesh").reset_index()
    out = tot.merge(ct, on="nct_id", how="left")
    for c in cols[1:]:
        out[c] = out[c].fillna(0).astype("Int64")
    return out[cols]


def agregar_overall_officials(overall_officials: pd.DataFrame) -> pd.DataFrame:
    """Número de responsables científicos y conteo de investigadores principales/directores."""
    cols = ["nct_id", "n_oficiales", "n_investigadores_principales", "n_directores_estudio"]
    if overall_officials.empty:
        return pd.DataFrame(columns=cols)
    rol = overall_officials["role"].astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)
    tmp = pd.DataFrame({
        "nct_id": overall_officials["nct_id"],
        "_pi": rol == "PRINCIPAL_INVESTIGATOR",
        "_sd": rol == "STUDY_DIRECTOR",
    })
    out = (
        tmp.groupby("nct_id", sort=False)
        .agg(
            n_oficiales=("_pi", "size"),
            n_investigadores_principales=("_pi", "sum"),
            n_directores_estudio=("_sd", "sum"),
        )
        .reset_index()
    )
    for c in cols[1:]:
        out[c] = out[c].astype("Int64")
    return out[cols]


def agregar_keywords(keywords: pd.DataFrame) -> pd.DataFrame:
    """Conteo de palabras clave y concatenación ordenada para representaciones de texto."""
    cols = ["nct_id", "n_palabras_clave", "texto_palabras_clave"]
    if keywords.empty:
        return pd.DataFrame(columns=cols)
    k = keywords.dropna(subset=["name"]).copy()
    k["name"] = k["name"].astype("string").str.strip()
    k = k[k["name"] != ""].sort_values(["nct_id", "name"])
    out = (
        k.groupby("nct_id", sort=False)["name"]
        .agg(n_palabras_clave="size", texto_palabras_clave=lambda s: "; ".join(s))
        .reset_index()
    )
    out["n_palabras_clave"] = out["n_palabras_clave"].astype("Int64")
    out["texto_palabras_clave"] = out["texto_palabras_clave"].astype("string")
    return out[cols]


# --------------------------------------------------------------------------------------
# Construcción de la tabla oro
# --------------------------------------------------------------------------------------
def cargar_tablas_plata(ids: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """Carga solo las columnas necesarias de `data/plata/`, filtrando por `ids` si se indica."""
    tablas: dict[str, pd.DataFrame] = {}
    for tabla, cols in COLUMNAS_PLATA.items():
        ruta = cfg.PLATA / f"{tabla}.parquet"
        esquema = set(pq.ParquetFile(ruta).schema.names)
        cols_presentes = [c for c in cols if c in esquema]
        df = pd.read_parquet(ruta, columns=cols_presentes)
        if ids is not None:
            df = df[df["nct_id"].isin(ids)].reset_index(drop=True)
        tablas[tabla] = df
    return tablas


def _unir_y_verificar(base: pd.DataFrame, bloque: pd.DataFrame, nombre: str,
                      registro: RegistroPasos, n_esperado: int) -> pd.DataFrame:
    verificar_un_renglon_por_estudio(bloque)
    unido = base.merge(bloque, on="nct_id", how="left")
    verificar_un_renglon_por_estudio(unido, n_esperado=n_esperado)
    registro.anotar(f"unión {nombre}", unido, n_esperado, nota=f"+{bloque.shape[1] - 1} columnas")
    return unido


def construir_tabla_oro(
    cohorte: pd.DataFrame,
    tablas_plata: dict[str, pd.DataFrame],
    libre_de_fuga: bool = False,
    quitar_oracion_fuga: bool = False,
    registro: RegistroPasos | None = None,
) -> tuple[pd.DataFrame, RegistroPasos]:
    """Construye la tabla analítica (1 renglón por estudio) a partir de la cohorte y capa plata."""
    reg = registro or RegistroPasos("oro_temporal" if libre_de_fuga else "oro_replicacion")
    cols_base = [c for c in ("nct_id", "terminado", "pais_principal", "conjunto") if c in cohorte]
    df = cohorte[cols_base].sort_values("nct_id").reset_index(drop=True)
    n = len(df)
    verificar_un_renglon_por_estudio(df, n_esperado=n)
    reg.anotar("base cohorte", df, n, columna_objetivo="terminado" if "terminado" in df else None)

    # 1. Tablas 1:1
    st = tablas_plata["studies"].copy()
    st_cols = [c for c in st.columns if c not in ("brief_title", "official_title")]
    st_rename = {}
    if "brief_title" in st:
        st_rename["brief_title"] = "texto_titulo_breve"
        st_cols.append("brief_title")
    if "official_title" in st:
        st_rename["official_title"] = "texto_titulo_oficial"
        st_cols.append("official_title")
    st = st[st_cols].rename(columns=st_rename)
    df = _unir_y_verificar(df, st, "studies", reg, n)

    if "eligibilities" in tablas_plata:
        el = tablas_plata["eligibilities"].rename(columns={"criteria": "texto_criterios"})
        df = _unir_y_verificar(df, el, "eligibilities", reg, n)

    if "designs" in tablas_plata:
        df = _unir_y_verificar(df, tablas_plata["designs"], "designs", reg, n)

    if "responsible_parties" in tablas_plata:
        df = _unir_y_verificar(df, tablas_plata["responsible_parties"], "responsible_parties", reg, n)

    if "brief_summaries" in tablas_plata:
        bs = tablas_plata["brief_summaries"].rename(columns={"description": "texto_resumen_breve"})
        df = _unir_y_verificar(df, bs, "brief_summaries", reg, n)

    if "detailed_descriptions" in tablas_plata:
        dd = tablas_plata["detailed_descriptions"].rename(columns={"description": "texto_descripcion_detallada"})
        df = _unir_y_verificar(df, dd, "detailed_descriptions", reg, n)

    # 2. Tablas 1:n agregadas
    agregadores = [
        ("facilities", agregar_facilities),
        ("countries", agregar_countries),
        ("sponsors", agregar_sponsors),
        ("interventions", agregar_interventions),
        ("design_groups", agregar_design_groups),
        ("design_outcomes", agregar_design_outcomes),
        ("browse_conditions", agregar_browse_conditions),
        ("overall_officials", agregar_overall_officials),
        ("keywords", agregar_keywords),
    ]
    for nombre, fn in agregadores:
        if nombre in tablas_plata:
            df = _unir_y_verificar(df, fn(tablas_plata[nombre]), nombre, reg, n)

    # Relleno de conteos en 0 cuando el estudio no tuvo renglones en la tabla 1:n
    cols_conteo = [c for c in df.columns if c.startswith("n_")]
    for c in cols_conteo:
        df[c] = df[c].fillna(0).astype("Int64")

    # Relleno de categorías faltantes tras left join (estudios sin registro en tabla 1:1 o 1:n)
    for c in ("patrocinador_principal_clase", "responsible_party_type", "gender", "sampling_method",
              "allocation", "intervention_model", "observational_model", "primary_purpose",
              "time_perspective", "masking", "study_type", "phase", "source_class", "plan_to_share_ipd"):
        if c in df:
            df[c] = df[c].astype("string").fillna(cfg.CATEGORIA_FALTANTE)

    # 3. Variables derivadas
    if "start_date" in df:
        inicio = pd.to_datetime(df["start_date"])
        df["anio_inicio"] = inicio.dt.year.astype("Int64")
        df["mes_inicio"] = inicio.dt.month.astype("Int64")
        if "study_first_submitted_date" in df:
            envio = pd.to_datetime(df["study_first_submitted_date"])
            df["retraso_registro_dias"] = (envio - inicio).dt.days.astype("Float64")
        if "completion_date" in df:
            termino = pd.to_datetime(df["completion_date"])
            dur = (termino - inicio).dt.days.astype("Float64")
            if "fechas_inconsistentes" in df:
                dur = dur.mask(df["fechas_inconsistentes"].fillna(False))
            df["duracion_planeada_dias"] = dur

    if "minimum_age" in df and "maximum_age" in df:
        rango = (df["maximum_age"].astype("Float64") - df["minimum_age"].astype("Float64"))
        if "edades_inconsistentes" in df:
            rango = rango.mask(df["edades_inconsistentes"].fillna(False))
        else:
            rango = rango.mask(rango < 0)
        df["rango_edad"] = rango.astype("Float64")

    if "n_sitios" in df:
        df["es_multicentrico"] = (df["n_sitios"] > 1).astype("boolean")
    if "n_paises" in df:
        df["es_multinacional"] = (df["n_paises"] > 1).astype("boolean")
    if "enrollment" in df and "n_sitios" in df:
        sitios = df["n_sitios"].astype("Float64").replace(0, np.nan)
        df["enrollment_por_sitio"] = (df["enrollment"].astype("Float64") / sitios).astype("Float64")

    cols_mask = [c for c in ("subject_masked", "caregiver_masked", "investigator_masked", "outcomes_assessor_masked") if c in df]
    if cols_mask:
        df["n_enmascarados"] = sum(df[c].fillna(False).astype("Int64") for c in cols_mask).astype("Int64")

    for col_txt, col_len in (
        ("texto_resumen_breve", "longitud_resumen_breve"),
        ("texto_descripcion_detallada", "longitud_descripcion_detallada"),
        ("texto_criterios", "longitud_criterios"),
    ):
        if col_txt in df:
            df[col_len] = df[col_txt].astype("string").str.len().fillna(0).astype("Int64")

    if "texto_criterios" in df:
        conteos = df["texto_criterios"].map(_contar_criterios)
        df["n_criterios_inclusion"] = pd.Series([c[0] for c in conteos], index=df.index, dtype="Int64")
        df["n_criterios_exclusion"] = pd.Series([c[1] for c in conteos], index=df.index, dtype="Int64")

    reg.anotar("variables derivadas", df, n, nota=f"{df.shape[1]} columnas totales")

    # 4. Normalización de booleanos nullable a categoría ternaria (TRUE / FALSE / MISSING)
    df = normalizar_booleanos_a_categoria(df)
    reg.anotar("normalización de booleanos", df, n, nota="boolean -> TRUE/FALSE/MISSING")

    # 5. Garantía libre de fuga para Análisis 3
    if libre_de_fuga:
        eliminar = [c for c in cfg.COLUMNAS_FUGA_TEMPORAL if c in df.columns]
        # También quitamos fechas crudas de envío/inicio si ya tenemos anio_inicio/mes_inicio/retraso
        df = df.drop(columns=eliminar)
        for col_txt in COLUMNAS_TEXTO_ORO:
            if col_txt in df:
                df[col_txt] = limpieza.quitar_vocabulario_terminacion(df[col_txt], quitar_oracion=quitar_oracion_fuga)
        restantes = set(cfg.COLUMNAS_FUGA_TEMPORAL) & set(df.columns)
        if restantes:
            raise AssertionError(f"Quedaron columnas con fuga temporal en Análisis 3: {sorted(restantes)}")
        reg.anotar(
            "filtro libre de fuga (Análisis 3)", df, n,
            nota=f"columnas eliminadas: {len(eliminar)}; textos filtrados (quitar_oracion={quitar_oracion_fuga})",
        )

    verificar_un_renglon_por_estudio(df, n_esperado=n)
    return df, reg


def construir_oro(objetivo: str = "ambas", quitar_oracion_fuga: bool = False) -> dict:
    """Construye y guarda las tablas oro de replicación y/o temporal en `data/oro/`."""
    cfg.ORO.mkdir(parents=True, exist_ok=True)
    ruta_manifiesto = cfg.ORO / "manifiesto.json"
    manifiesto = json.loads(ruta_manifiesto.read_text()) if ruta_manifiesto.exists() else {"tablas": {}}

    tareas: list[tuple[str, str, bool]] = []
    if objetivo in ("replicacion", "ambas"):
        tareas.append(("tabla_replicacion", "cohorte_replicacion.parquet", False))
    if objetivo in ("temporal", "ambas"):
        tareas.append(("tabla_temporal", "cohorte_temporal.parquet", True))

    for nombre_salida, archivo_cohorte, libre_de_fuga in tareas:
        cohorte = pd.read_parquet(cfg.ORO / archivo_cohorte)
        tablas_plata = cargar_tablas_plata(ids=set(cohorte["nct_id"]))
        tabla_oro, reg = construir_tabla_oro(
            cohorte, tablas_plata, libre_de_fuga=libre_de_fuga, quitar_oracion_fuga=quitar_oracion_fuga
        )
        destino = cfg.ORO / f"{nombre_salida}.parquet"
        tabla_oro.to_parquet(destino, index=False)
        reg.guardar()
        manifiesto["tablas"][nombre_salida] = {
            "renglones": len(tabla_oro),
            "columnas": tabla_oro.shape[1],
            "libre_de_fuga": libre_de_fuga,
            "quitar_oracion_fuga": quitar_oracion_fuga if libre_de_fuga else False,
            "archivo": destino.name,
        }
        print(f"{nombre_salida:<24} {len(tabla_oro):>10,} renglones  {tabla_oro.shape[1]:>3} col", flush=True)
        del tabla_oro, tablas_plata

    manifiesto["fecha_construccion_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ruta_manifiesto.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False))
    return manifiesto


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohorte", choices=("replicacion", "temporal", "ambas"), default="ambas")
    parser.add_argument("--quitar-oracion-fuga", action="store_true",
                        help="En Análisis 3, elimina oraciones completas con vocabulario de terminación")
    args = parser.parse_args()
    construir_oro(args.cohorte, quitar_oracion_fuga=args.quitar_oracion_fuga)


if __name__ == "__main__":
    main()
