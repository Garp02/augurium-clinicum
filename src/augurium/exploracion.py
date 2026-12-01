"""Exploración de los datos mediante un cubo OLAP multidimensional (sección 2.3 de CRISP-DM).

Opera sobre la tabla analítica de la capa oro (`oro.py`, un renglón por estudio) y permite
analizar la terminación anticipada (general y por bajo reclutamiento) a través de jerarquías
de dimensiones clínicas, geográficas, temporales y operativas:

  - Jerarquías conceptuales (`JERARQUIAS`):
      * tiempo:         periodo_inicio (lustros) -> anio_inicio -> trimestre_inicio
      * geografia:      alcance_geografico -> region_eeuu -> pais_principal
      * diseno:         study_type -> phase -> allocation
      * patrocinio:     sector_patrocinio -> patrocinador_principal_clase
      * escala_sitios:  es_multicentrico -> tramo_sitios
      * escala_muestra: tramo_enrollment

  - Operaciones OLAP (`CuboOLAP`):
      * `agregar`:    cálculo de medidas sobre cualquier subconjunto de dimensiones.
      * `roll_up`:    ascenso en una jerarquía conceptual o reducción de dimensiones.
      * `drill_down`: descenso hacia mayor granularidad en una jerarquía o adición de dimensión.
      * `slice_cubo`: corte fijando el valor de una dimensión.
      * `dice_cubo`:  subcubo filtrando simultáneamente múltiples dimensiones/predicados.
      * `pivote`:     matriz bidimensional para cualquier medida y soporte mínimo.

Uso desde línea de comandos (cuando exista `data/oro/tabla_replicacion.parquet`):
    python -m augurium.exploracion
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from augurium import config as cfg
from augurium import etiquetas

JERARQUIAS: dict[str, list[str]] = {
    "tiempo": ["periodo_inicio", "anio_inicio", "trimestre_inicio"],
    "geografia": ["alcance_geografico", "region_eeuu", "pais_principal"],
    "diseno": ["study_type", "phase", "allocation"],
    "patrocinio": ["sector_patrocinio", "patrocinador_principal_clase"],
    "escala_sitios": ["es_multicentrico", "tramo_sitios"],
    "escala_muestra": ["tramo_enrollment"],
}

MEDIDAS_PRINCIPALES = (
    "n_estudios",
    "prop_cubo",
    "n_terminados",
    "tasa_terminacion",
    "lift_terminacion",
    "n_bajo_reclutamiento",
    "tasa_bajo_reclutamiento",
    "mediana_sitios",
    "mediana_enrollment",
    "mediana_duracion_dias",
    "mediana_criterios",
)


# --------------------------------------------------------------------------------------
# Discretización y enriquecimiento dimensional
# --------------------------------------------------------------------------------------
def _b(cond: pd.Series) -> np.ndarray:
    """Convierte una serie booleana nullable de pandas a ndarray bool puro para np.select."""
    return cond.fillna(False).to_numpy(dtype=bool)


def _discretizar_periodo(anio: pd.Series) -> pd.Series:
    a = pd.to_numeric(anio, errors="coerce")
    condiciones = [
        _b(a.isna()),
        _b(a < 2000),
        _b(a.between(2000, 2004)),
        _b(a.between(2005, 2009)),
        _b(a.between(2010, 2014)),
        _b(a.between(2015, 2019)),
        _b(a >= 2020),
    ]
    etiquetas_per = [
        cfg.CATEGORIA_FALTANTE,
        "ANTES_2000",
        "2000-2004",
        "2005-2009",
        "2010-2014",
        "2015-2019",
        "2020+",
    ]
    return pd.Series(np.select(condiciones, etiquetas_per, default=cfg.CATEGORIA_FALTANTE),
                     index=anio.index, dtype="string")


def _discretizar_sitios(n_sitios: pd.Series) -> pd.Series:
    s = pd.to_numeric(n_sitios, errors="coerce")
    condiciones = [
        _b(s.isna()),
        _b(s <= 0),
        _b(s == 1),
        _b(s.between(2, 5)),
        _b(s.between(6, 20)),
        _b(s >= 21),
    ]
    tramos = [cfg.CATEGORIA_FALTANTE, "0", "1", "2-5", "6-20", "21+"]
    return pd.Series(np.select(condiciones, tramos, default=cfg.CATEGORIA_FALTANTE),
                     index=n_sitios.index, dtype="string")


def _discretizar_enrollment(enrollment: pd.Series) -> pd.Series:
    e = pd.to_numeric(enrollment, errors="coerce")
    condiciones = [
        _b(e.isna() | (e <= 0)),
        _b(e.between(1, 50)),
        _b(e.between(51, 200)),
        _b(e.between(201, 1000)),
        _b(e >= 1001),
    ]
    tramos = ["0_O_MISSING", "1-50", "51-200", "201-1000", "1001+"]
    return pd.Series(np.select(condiciones, tramos, default="0_O_MISSING"),
                     index=enrollment.index, dtype="string")


def _clasificar_sector_patrocinio(clase: pd.Series) -> pd.Series:
    c = clase.astype("string").str.upper().fillna(cfg.CATEGORIA_FALTANTE)
    publico = {"NIH", "FED", "U_S_FED", "OTHER_GOV"}
    condiciones = [
        _b(c == cfg.CATEGORIA_FALTANTE),
        _b(c == "INDUSTRY"),
        _b(c.isin(publico)),
    ]
    sectores = [cfg.CATEGORIA_FALTANTE, "INDUSTRIA", "PUBLICO_GUBERNAMENTAL"]
    return pd.Series(np.select(condiciones, sectores, default="ACADEMICO_U_OTRO"),
                     index=clase.index, dtype="string")


def preparar_dimensiones_olap(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega dimensiones discretizadas y jerárquicas sin alterar las columnas existentes."""
    out = df.copy()

    # Jerarquía temporal
    if "anio_inicio" not in out and "start_date" in out:
        inicio = pd.to_datetime(out["start_date"], errors="coerce")
        out["anio_inicio"] = inicio.dt.year.astype("Int64")
        out["mes_inicio"] = inicio.dt.month.astype("Int64")

    if "anio_inicio" in out:
        out["periodo_inicio"] = _discretizar_periodo(out["anio_inicio"])
        if "mes_inicio" in out:
            mes = pd.to_numeric(out["mes_inicio"], errors="coerce")
            trim = ((mes - 1) // 3 + 1).astype("Int64")
            anio_txt = out["anio_inicio"].astype("string")
            trim_txt = trim.astype("string")
            ambos = _b(out["anio_inicio"].notna() & trim.notna())
            out["trimestre_inicio"] = pd.Series(cfg.CATEGORIA_FALTANTE, index=out.index, dtype="string")
            out.loc[ambos, "trimestre_inicio"] = anio_txt[ambos] + "-T" + trim_txt[ambos]

    # Jerarquía geográfica
    if "pais_principal" in out:
        pais = out["pais_principal"].astype("string").fillna(cfg.CATEGORIA_FALTANTE)
        out["pais_principal"] = pais
        out["region_eeuu"] = pd.Series(
            np.select(
                [_b(pais == cfg.CATEGORIA_FALTANTE), _b(pais == "United States")],
                [cfg.CATEGORIA_FALTANTE, "EEUU"],
                default="FUERA_EEUU",
            ),
            index=out.index,
            dtype="string",
        )

    if "n_paises" in out:
        npaises = pd.to_numeric(out["n_paises"], errors="coerce").fillna(0)
        out["alcance_geografico"] = pd.Series(
            np.select([_b(npaises <= 0), _b(npaises == 1)], ["SIN_PAIS", "UNINACIONAL"], default="MULTINACIONAL"),
            index=out.index,
            dtype="string",
        )
    elif "es_multinacional" in out:
        em = out["es_multinacional"].astype("string").str.upper()
        out["alcance_geografico"] = pd.Series(
            np.select([_b(em == "TRUE"), _b(em == "FALSE")], ["MULTINACIONAL", "UNINACIONAL"], default="SIN_PAIS"),
            index=out.index,
            dtype="string",
        )

    # Patrocinio y escalas operativas
    if "patrocinador_principal_clase" in out:
        out["sector_patrocinio"] = _clasificar_sector_patrocinio(out["patrocinador_principal_clase"])

    if "n_sitios" in out:
        out["tramo_sitios"] = _discretizar_sitios(out["n_sitios"])
        if "es_multicentrico" not in out:
            out["es_multicentrico"] = pd.Series(
                np.where(_b(pd.to_numeric(out["n_sitios"], errors="coerce").fillna(0) > 1), "TRUE", "FALSE"),
                index=out.index,
                dtype="string",
            )

    if "enrollment" in out:
        out["tramo_enrollment"] = _discretizar_enrollment(out["enrollment"])

    # Criterios totales y bandera auxiliar de bajo reclutamiento
    if "n_criterios_inclusion" in out and "n_criterios_exclusion" in out:
        out["_n_criterios_total"] = (
            pd.to_numeric(out["n_criterios_inclusion"], errors="coerce").fillna(0)
            + pd.to_numeric(out["n_criterios_exclusion"], errors="coerce").fillna(0)
        ).astype("Float64")

    if "why_stopped" in out and "terminado" in out:
        regla = etiquetas.es_bajo_reclutamiento(out["why_stopped"])
        term = _b(out["terminado"] == 1)
        es_br = _b(regla == 1)
        out["_bajo_reclutamiento"] = (term & es_br).astype("int8")
        out["_en_universo_a2"] = ((~term) | (term & es_br)).astype("int8")

    return out


# --------------------------------------------------------------------------------------
# Cubo OLAP
# --------------------------------------------------------------------------------------
class CuboOLAP:
    """Cubo OLAP en memoria sobre la tabla analítica de estudios clínicos."""

    def __init__(
        self,
        df: pd.DataFrame,
        preparar: bool = True,
        tasa_referencia_global: float | None = None,
        jerarquias: dict[str, list[str]] | None = None,
    ) -> None:
        if "terminado" not in df.columns:
            raise ValueError("El DataFrame del cubo debe contener la columna objetivo 'terminado'.")
        self.datos = preparar_dimensiones_olap(df) if preparar else df.copy()
        self.jerarquias = jerarquias or JERARQUIAS
        self.tasa_referencia_global = (
            float(tasa_referencia_global)
            if tasa_referencia_global is not None
            else (float(self.datos["terminado"].mean()) if len(self.datos) else float("nan"))
        )

    def __len__(self) -> int:
        return len(self.datos)

    @property
    def dimensiones_disponibles(self) -> list[str]:
        excluidas = {"nct_id", "terminado", "why_stopped"} | {
            c for c in self.datos.columns if c.startswith("texto_") or c.startswith("_")
        }
        return [
            c for c in self.datos.columns
            if c not in excluidas and (
                pd.api.types.is_string_dtype(self.datos[c].dtype)
                or pd.api.types.is_object_dtype(self.datos[c].dtype)
                or c in ("anio_inicio", "mes_inicio")
            )
        ]

    def _validar_dimensiones(self, dimensiones: Sequence[str]) -> list[str]:
        dims = list(dict.fromkeys(dimensiones))
        faltantes = [d for d in dims if d not in self.datos.columns]
        if faltantes:
            raise KeyError(f"Dimensiones inexistentes en el cubo: {faltantes}")
        return dims

    # ---- Agregación multidimensional ----
    def agregar(
        self,
        dimensiones: Sequence[str] | str = (),
        min_estudios: int = 1,
        ordenar_por: str | None = "n_estudios",
        ascendente: bool = False,
    ) -> pd.DataFrame:
        """Agrega medidas sobre `dimensiones` (si está vacío, devuelve el total global del cubo)."""
        if isinstance(dimensiones, str):
            dimensiones = [dimensiones]
        dims = self._validar_dimensiones(dimensiones)
        d = self.datos

        if len(d) == 0:
            cols = [*dims, "n_estudios", "prop_cubo", "n_terminados", "tasa_terminacion", "lift_terminacion"]
            return pd.DataFrame(columns=cols)

        trabajo = d.copy()
        for col in dims:
            if pd.api.types.is_integer_dtype(trabajo[col].dtype):
                trabajo[col] = trabajo[col].astype("string").fillna(cfg.CATEGORIA_FALTANTE)
            else:
                trabajo[col] = trabajo[col].astype("string").fillna(cfg.CATEGORIA_FALTANTE)

        if not dims:
            trabajo["_total"] = "TOTAL"
            grupo_cols = ["_total"]
        else:
            grupo_cols = dims

        agrupado = trabajo.groupby(grupo_cols, sort=False, dropna=False)
        res = agrupado.agg(
            n_estudios=("terminado", "size"),
            n_terminados=("terminado", "sum"),
        ).reset_index()

        if not dims:
            res = res.drop(columns=["_total"])

        total_cubo = len(trabajo)
        res["n_estudios"] = res["n_estudios"].astype("int64")
        res["n_terminados"] = res["n_terminados"].astype("int64")
        res["prop_cubo"] = (res["n_estudios"] / total_cubo).round(4)
        res["tasa_terminacion"] = (res["n_terminados"] / res["n_estudios"]).round(4)

        base = self.tasa_referencia_global
        if base and not np.isnan(base) and base > 0:
            res["lift_terminacion"] = ((res["n_terminados"] / res["n_estudios"]) / base).round(4)
        else:
            res["lift_terminacion"] = np.nan

        if "_bajo_reclutamiento" in trabajo.columns:
            aux_a2 = agrupado.agg(
                n_bajo_reclutamiento=("_bajo_reclutamiento", "sum"),
                _den_a2=("_en_universo_a2", "sum"),
            ).reset_index(drop=True)
            res["n_bajo_reclutamiento"] = aux_a2["n_bajo_reclutamiento"].astype("int64")
            den = aux_a2["_den_a2"].replace(0, np.nan)
            res["tasa_bajo_reclutamiento"] = (aux_a2["n_bajo_reclutamiento"] / den).round(4)

        pares_mediana = [
            ("n_sitios", "mediana_sitios"),
            ("enrollment", "mediana_enrollment"),
            ("duracion_planeada_dias", "mediana_duracion_dias"),
            ("_n_criterios_total", "mediana_criterios"),
        ]
        for col_origen, col_medida in pares_mediana:
            if col_origen in trabajo.columns:
                med = agrupado[col_origen].median().reset_index(drop=True)
                res[col_medida] = med.astype("Float64").round(2)

        if min_estudios > 1:
            res = res[res["n_estudios"] >= int(min_estudios)].reset_index(drop=True)

        if ordenar_por and ordenar_por in res.columns and len(res) > 1:
            res = res.sort_values(ordenar_por, ascending=ascendente, kind="mergesort").reset_index(drop=True)

        return res

    # ---- Slice & Dice ----
    def slice_cubo(self, dimension: str, valor: object) -> CuboOLAP:
        """Operación SLICE: fija una dimensión a un valor único y devuelve el subcubo resultante."""
        self._validar_dimensiones([dimension])
        col = self.datos[dimension]
        if pd.isna(valor):
            mascara = col.isna()
        else:
            mascara = (col.astype("string") == str(valor)).fillna(False)
        return CuboOLAP(
            self.datos.loc[mascara].reset_index(drop=True),
            preparar=False,
            tasa_referencia_global=self.tasa_referencia_global,
            jerarquias=self.jerarquias,
        )

    def dice_cubo(
        self,
        filtros: dict[str, Iterable[object] | Callable[[pd.Series], pd.Series]],
    ) -> CuboOLAP:
        """Operación DICE: recorta un subcubo con condiciones simultáneas sobre múltiples dimensiones."""
        self._validar_dimensiones(list(filtros.keys()))
        mascara = pd.Series(True, index=self.datos.index)
        for dim, criterio in filtros.items():
            serie = self.datos[dim]
            if callable(criterio):
                parcial = criterio(serie).fillna(False)
            else:
                valores_str = {str(v) for v in criterio if not pd.isna(v)}
                incluye_na = any(pd.isna(v) for v in criterio)
                parcial = serie.astype("string").isin(valores_str).fillna(False)
                if incluye_na:
                    parcial = parcial | serie.isna()
            mascara = mascara & parcial
        return CuboOLAP(
            self.datos.loc[mascara].reset_index(drop=True),
            preparar=False,
            tasa_referencia_global=self.tasa_referencia_global,
            jerarquias=self.jerarquias,
        )

    # ---- Roll-up & Drill-down ----
    def _buscar_jerarquia(self, clave: str) -> tuple[str | None, list[str] | None]:
        if clave in self.jerarquias:
            return clave, [n for n in self.jerarquias[clave] if n in self.datos.columns]
        for nombre, niveles in self.jerarquias.items():
            if clave in niveles:
                return nombre, [n for n in niveles if n in self.datos.columns]
        return None, None

    def roll_up(
        self,
        dimensiones_actuales: Sequence[str],
        objetivo: str,
        min_estudios: int = 1,
    ) -> tuple[list[str], pd.DataFrame]:
        """Operación ROLL-UP: sube un nivel en la jerarquía de `objetivo` o elimina la dimensión."""
        dims = self._validar_dimensiones(dimensiones_actuales)
        _, niveles = self._buscar_jerarquia(objetivo)

        nuevas: list[str] = []
        modificado = False
        if niveles:
            presentes = [d for d in dims if d in niveles]
            if presentes:
                mas_fino = max(presentes, key=lambda x: niveles.index(x))
                idx = niveles.index(mas_fino)
                padre = niveles[idx - 1] if idx > 0 else None
                for d in dims:
                    if d == mas_fino:
                        if padre and padre not in dims:
                            nuevas.append(padre)
                        modificado = True
                    elif d in niveles and padre and niveles.index(d) > niveles.index(padre):
                        continue
                    else:
                        nuevas.append(d)

        if not modificado:
            if objetivo not in dims:
                raise ValueError(f"No se puede aplicar roll_up sobre '{objetivo}' desde {dims}.")
            nuevas = [d for d in dims if d != objetivo]

        nuevas = list(dict.fromkeys(nuevas))
        return nuevas, self.agregar(nuevas, min_estudios=min_estudios)

    def drill_down(
        self,
        dimensiones_actuales: Sequence[str],
        objetivo: str,
        min_estudios: int = 1,
    ) -> tuple[list[str], pd.DataFrame]:
        """Operación DRILL-DOWN: desciende un nivel en la jerarquía de `objetivo` o agrega la dimensión."""
        dims = self._validar_dimensiones(dimensiones_actuales)
        es_nombre_jerarquia = objetivo in self.jerarquias
        _, niveles = self._buscar_jerarquia(objetivo)

        nuevas = list(dims)
        if niveles and (es_nombre_jerarquia or objetivo in dims):
            presentes = [d for d in dims if d in niveles]
            if not presentes:
                nuevas.append(niveles[0])
            else:
                mas_fino = max(presentes, key=lambda x: niveles.index(x))
                idx = niveles.index(mas_fino)
                if idx + 1 >= len(niveles):
                    raise ValueError(
                        f"La dimensión '{mas_fino}' ya está en el nivel más detallado de su jerarquía ({niveles})."
                    )
                hijo = niveles[idx + 1]
                pos = nuevas.index(mas_fino)
                nuevas[pos] = hijo
        else:
            self._validar_dimensiones([objetivo])
            if objetivo not in nuevas:
                nuevas.append(objetivo)

        nuevas = list(dict.fromkeys(nuevas))
        return nuevas, self.agregar(nuevas, min_estudios=min_estudios)

    # ---- Tabla pivote 2D ----
    def pivote(
        self,
        filas: str,
        columnas: str,
        medida: str = "tasa_terminacion",
        min_estudios: int = 10,
    ) -> pd.DataFrame:
        """Construye una matriz bidimensional `filas x columnas` para `medida`."""
        tabla = self.agregar([filas, columnas], min_estudios=min_estudios, ordenar_por=None)
        if tabla.empty:
            return pd.DataFrame()
        if medida not in tabla.columns:
            raise KeyError(f"La medida '{medida}' no existe en la tabla agregada ({list(tabla.columns)}).")
        return tabla.pivot(index=filas, columns=columnas, values=medida)


# --------------------------------------------------------------------------------------
# Visualización y generación de reportes reproducibles
# --------------------------------------------------------------------------------------
def graficar_tasas_dimension(
    tabla_dim: pd.DataFrame,
    dimension: str,
    medida: str = "tasa_terminacion",
    tasa_referencia: float | None = None,
    top_n: int = 15,
    titulo: str | None = None,
    ruta_salida: Path | None = None,
) -> plt.Figure:
    """Gráfico de barras horizontales de la tasa de terminación con tamaño de muestra anotado."""
    sub = tabla_dim.head(top_n).sort_values(medida, ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.42 * len(sub) + 1.2)))
    valores = sub[medida].to_numpy(dtype=float)
    etiquetas_y = sub[dimension].astype(str).tolist()

    barras = ax.barh(etiquetas_y, valores, color="#2b5c8f", alpha=0.88)
    if tasa_referencia is not None and not np.isnan(tasa_referencia):
        ax.axvline(tasa_referencia, color="#b22222", linestyle="--", linewidth=1.2,
                   label=f"Promedio global ({tasa_referencia:.1%})")
        ax.legend(loc="lower right", frameon=False)

    max_val = float(np.nanmax(valores)) if len(valores) else 0.2
    ax.set_xlim(0, max_val * 1.25 if max_val > 0 else 0.25)
    for barra, (_, fila) in zip(barras, sub.iterrows()):
        v = float(fila[medida])
        n = int(fila["n_estudios"])
        ax.text(v + max_val * 0.015, barra.get_y() + barra.get_height() / 2,
                f"{v:.1%} (n={n:,})", va="center", fontsize=8.5)

    ax.set_xlabel(medida.replace("_", " ").capitalize())
    ax.set_title(titulo or f"{medida} por {dimension}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    if ruta_salida is not None:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_salida, dpi=180, bbox_inches="tight")
    return fig


def graficar_heatmap_pivote(
    matriz: pd.DataFrame,
    titulo: str = "",
    formato: str = ".1%",
    ruta_salida: Path | None = None,
) -> plt.Figure:
    """Mapa de calor anotado para una matriz pivote bidimensional del cubo OLAP."""
    fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * matriz.shape[1] + 2), max(4.0, 0.55 * matriz.shape[0] + 1.5)))
    vals = matriz.to_numpy(dtype=float)
    im = ax.imshow(vals, aspect="auto", cmap="YlOrRd")
    fig.colorbar(im, ax=ax, shrink=0.85)

    ax.set_xticks(range(matriz.shape[1]), labels=[str(c) for c in matriz.columns], rotation=35, ha="right")
    ax.set_yticks(range(matriz.shape[0]), labels=[str(i) for i in matriz.index])

    umbral_color = np.nanmean(vals) if not np.isnan(vals).all() else 0.0
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            v = vals[i, j]
            texto = "—" if np.isnan(v) else format(v, formato)
            color_txt = "white" if (not np.isnan(v) and v > umbral_color * 1.35) else "black"
            ax.text(j, i, texto, ha="center", va="center", fontsize=8.5, color=color_txt)

    if titulo:
        ax.set_title(titulo)
    fig.tight_layout()
    if ruta_salida is not None:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_salida, dpi=180, bbox_inches="tight")
    return fig


def generar_reportes_olap(
    df_oro: pd.DataFrame,
    dir_reportes: Path = cfg.REPORTES,
    min_estudios: int = 30,
) -> dict[str, pd.DataFrame]:
    """Ejecuta las vistas canónicas del cubo OLAP y guarda tablas CSV y figuras en `dir_reportes`."""
    dir_reportes.mkdir(parents=True, exist_ok=True)
    dir_fig = dir_reportes / "figuras"
    dir_fig.mkdir(parents=True, exist_ok=True)

    cubo = CuboOLAP(df_oro)
    salidas: dict[str, pd.DataFrame] = {
        "global": cubo.agregar(),
        "por_fase": cubo.agregar("phase", min_estudios=1, ordenar_por="tasa_terminacion"),
        "por_patrocinador": cubo.agregar("patrocinador_principal_clase", min_estudios=1, ordenar_por="tasa_terminacion"),
        "por_periodo": cubo.agregar("periodo_inicio", min_estudios=1, ordenar_por="periodo_inicio", ascendente=True),
        "por_escala_sitios": cubo.agregar("tramo_sitios", min_estudios=1, ordenar_por="n_estudios"),
        "por_pais_top": cubo.agregar("pais_principal", min_estudios=min_estudios, ordenar_por="n_estudios"),
        "pivote_fase_patrocinador": cubo.pivote(
            "phase", "sector_patrocinio", medida="tasa_terminacion", min_estudios=min_estudios
        ),
    }

    # Operación Slice: solo estudios intervencionales
    if "study_type" in cubo.datos.columns:
        intervencional = cubo.slice_cubo("study_type", "INTERVENTIONAL")
        salidas["slice_intervencional_fase_alloc"] = intervencional.agregar(
            ["phase", "allocation"], min_estudios=min_estudios, ordenar_por="lift_terminacion"
        )

    # Operación Dice: fases clínicas II-III en industria vs académico/público
    if {"phase", "sector_patrocinio"}.issubset(cubo.datos.columns):
        sub_dice = cubo.dice_cubo({
            "phase": ["PHASE2", "PHASE3", "PHASE2_PHASE3"],
            "sector_patrocinio": ["INDUSTRIA", "ACADEMICO_U_OTRO", "PUBLICO_GUBERNAMENTAL"],
        })
        salidas["dice_fases23_sector_sitios"] = sub_dice.agregar(
            ["phase", "sector_patrocinio", "es_multicentrico"],
            min_estudios=max(1, min_estudios // 2),
            ordenar_por="tasa_terminacion",
        )

    for nombre, tabla in salidas.items():
        if nombre.startswith("pivote_"):
            tabla.to_csv(dir_reportes / f"olap_{nombre}.csv")
        else:
            tabla.to_csv(dir_reportes / f"olap_{nombre}.csv", index=False)

    if len(salidas["por_fase"]):
        fig1 = graficar_tasas_dimension(
            salidas["por_fase"], "phase",
            tasa_referencia=cubo.tasa_referencia_global,
            titulo="Tasa de terminación anticipada por fase clínica",
            ruta_salida=dir_fig / "olap_tasa_por_fase.png",
        )
        plt.close(fig1)

    if not salidas["pivote_fase_patrocinador"].empty:
        fig2 = graficar_heatmap_pivote(
            salidas["pivote_fase_patrocinador"],
            titulo="Tasa de terminación: Fase × Sector de patrocinio",
            ruta_salida=dir_fig / "olap_heatmap_fase_sector.png",
        )
        plt.close(fig2)

    return salidas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--entrada",
        type=Path,
        default=cfg.ORO / "tabla_replicacion.parquet",
        help="Ruta al archivo Parquet de la capa oro (por omisión: data/oro/tabla_replicacion.parquet)",
    )
    parser.add_argument("--min-estudios", type=int, default=30, help="Soporte mínimo por celda")
    args = parser.parse_args()

    if not args.entrada.exists():
        raise FileNotFoundError(
            f"No se encontró {args.entrada}. Ejecuta primero `python -m augurium.oro` o coloca el Parquet en data/oro/."
        )
    df = pd.read_parquet(args.entrada)
    vistas = generar_reportes_olap(df, min_estudios=args.min_estudios)
    print(f"Vistas OLAP generadas en {cfg.REPORTES}: {', '.join(vistas.keys())}")


if __name__ == "__main__":
    main()
