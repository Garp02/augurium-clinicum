"""Base de datos analítica local (DuckDB) con el esquema de AACT sobre las capas del proyecto (H02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from augurium import config as cfg

RUTA_DB = cfg.DATOS / "aact.duckdb"
DIR_SQL = cfg.RAIZ / "sql"
CAPAS = {"ctgov": cfg.BRONCE, "plata": cfg.PLATA, "oro": cfg.ORO}


def conectar(solo_lectura: bool = False, ruta: Path = RUTA_DB) -> duckdb.DuckDBPyConnection:
    """Abre conexión a la base DuckDB local (o en memoria si `ruta` es ':memory:')."""
    if str(ruta) != ":memory:":
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(ruta), read_only=solo_lectura)


def crear_esquemas(
    con: duckdb.DuckDBPyConnection,
    capas: dict[str, Path] | None = None,
) -> dict[str, list[str]]:
    """Crea una vista por archivo Parquet en cada capa sin duplicar datos en disco."""
    creadas: dict[str, list[str]] = {}
    for esquema, carpeta in (capas or CAPAS).items():
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {esquema}")
        creadas[esquema] = []
        if not Path(carpeta).exists():
            continue
        for archivo in sorted(Path(carpeta).glob("*.parquet")):
            ruta = archivo.resolve().as_posix().replace("'", "''")
            con.execute(
                f'CREATE OR REPLACE VIEW {esquema}."{archivo.stem}" '
                f"AS SELECT * FROM read_parquet('{ruta}')"
            )
            creadas[esquema].append(archivo.stem)
    return creadas


def ejecutar_sql(con: duckdb.DuckDBPyConnection, nombre: str, **parametros: Any) -> pd.DataFrame:
    """Ejecuta `sql/<nombre>` con parámetros con nombre (`$parametro`) y devuelve un DataFrame."""
    texto = (DIR_SQL / nombre).read_text(encoding="utf-8")
    return con.execute(texto, parametros).df()
