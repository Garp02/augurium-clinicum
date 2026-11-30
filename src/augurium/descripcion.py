"""Informe de descripción de los datos de la capa bronce.

Para cada tabla: renglones, columnas, tipo de dato, valores distintos y faltantes por columna,
y la relación con `studies` (1:1 o 1:n), que determina si requiere agregación (3.3.4).
"""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from augurium import config as cfg


def describir_tabla(tabla: str) -> tuple[dict, pd.DataFrame]:
    df = pd.read_parquet(cfg.BRONCE / f"{tabla}.parquet")
    por_estudio = df["nct_id"].value_counts()
    resumen = {
        "tabla": tabla,
        "renglones": len(df),
        "columnas": df.shape[1],
        "estudios": int(por_estudio.size),
        "max_renglones_por_estudio": int(por_estudio.max()) if len(por_estudio) else 0,
        "relacion": "1:1" if (por_estudio <= 1).all() else "1:n",
    }
    columnas = pd.DataFrame({
        "tabla": tabla,
        "columna": df.columns,
        "tipo": [str(t) for t in df.dtypes],
        "distintos": [df[c].nunique(dropna=True) for c in df.columns],
        "faltantes": df.isna().sum().to_numpy(),
    })
    columnas["prop_faltantes"] = (columnas["faltantes"] / max(len(df), 1)).round(4)
    return resumen, columnas


def describir_bronce(tablas: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    tablas = tablas or [t for t in cfg.TABLAS_AACT if (cfg.BRONCE / f"{t}.parquet").exists()]
    resumenes, columnas = zip(*(describir_tabla(t) for t in tablas))
    r, c = pd.DataFrame(resumenes), pd.concat(columnas, ignore_index=True)
    cfg.REPORTES.mkdir(parents=True, exist_ok=True)
    r.to_csv(cfg.REPORTES / "descripcion_tablas.csv", index=False)
    c.to_csv(cfg.REPORTES / "descripcion_columnas.csv", index=False)
    return r, c


def num_renglones(tabla: str) -> int:
    return pq.ParquetFile(cfg.BRONCE / f"{tabla}.parquet").metadata.num_rows
