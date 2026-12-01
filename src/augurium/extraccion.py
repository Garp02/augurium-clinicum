"""Extracción de AACT a la capa bronce en Parquet.

Cada tabla se descarga con un cursor del lado del servidor, en bloques, y se escribe con un
esquema Arrow derivado de `information_schema` (así un bloque con puros nulos no cambia el
tipo de la columna). Al terminar se escribe `data/bronze/manifiesto.json` con la fecha de
extracción y el número de renglones y columnas de cada tabla.

Uso:
    python -m augurium.extraccion # todas las tablas
    python -m augurium.extraccion studies keywords
    python -m augurium.extraccion --limite 1000 # prueba rápida
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from augurium.config import BRONCE, ESQUEMA_AACT, REPORTES, TABLAS_AACT
from augurium.db import conectar

TAMANIO_BLOQUE = 100_000

_TIPOS_PG_A_ARROW = {
    "character varying": pa.string(),
    "character": pa.string(),
    "text": pa.string(),
    "integer": pa.int64(),
    "bigint": pa.int64(),
    "smallint": pa.int64(),
    "numeric": pa.float64(),
    "double precision": pa.float64(),
    "real": pa.float64(),
    "boolean": pa.bool_(),
    "date": pa.date32(),
    "timestamp without time zone": pa.timestamp("us"),
    "timestamp with time zone": pa.timestamp("us", tz="UTC"),
}


def _columnas_tabla(conexion, tabla: str) -> list[tuple[str, str]]:
    with conexion.cursor() as cur:
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
            (ESQUEMA_AACT, tabla),
        )
        columnas = cur.fetchall()
    if not columnas:
        raise ValueError(f"La tabla {ESQUEMA_AACT}.{tabla} no existe")
    return columnas


def _expresion(columna: str, tipo_pg: str) -> str:
    # numeric llega como decimal.Decimal; se convierte a double en el servidor
    return f'"{columna}"::double precision' if tipo_pg == "numeric" else f'"{columna}"'


def sha256_archivo(ruta: Path) -> str:
    """Calcula el hash SHA-256 de un archivo en bloques de 1 MiB."""
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def verificar_instantanea(
    dir_bronce: Path = BRONCE,
    ruta_manifiesto: Path = REPORTES / "manifiesto_bronce.json",
) -> dict[str, str]:
    """Verifica que los Parquet de `dir_bronce` coincidan con los SHA-256 del manifiesto oficial."""
    if not ruta_manifiesto.exists():
        raise FileNotFoundError(f"No existe el manifiesto oficial: {ruta_manifiesto}")
    manifiesto = json.loads(ruta_manifiesto.read_text(encoding="utf-8"))
    verificados: dict[str, str] = {}
    errores: list[str] = []
    for tabla, info in manifiesto.get("tablas", {}).items():
        esperado = info.get("sha256")
        if not esperado:
            errores.append(f"{tabla}: sin sha256 en el manifiesto")
            continue
        archivo = dir_bronce / info["archivo"]
        if not archivo.exists():
            errores.append(f"{tabla}: archivo faltante ({archivo})")
            continue
        actual = sha256_archivo(archivo)
        if actual != esperado:
            errores.append(f"{tabla}: hash distinto (esperado {esperado[:12]}..., actual {actual[:12]}...)")
        else:
            verificados[tabla] = actual
    if errores:
        raise ValueError("Instantánea de bronce no coincide con el manifiesto oficial:\n  - " + "\n  - ".join(errores))
    return verificados


def extraer_tabla(conexion, tabla: str, limite: int | None = None) -> dict:
    """Descarga una tabla completa a data/bronze/<tabla>.parquet y devuelve sus metadatos."""
    BRONCE.mkdir(parents=True, exist_ok=True)
    columnas_pg = _columnas_tabla(conexion, tabla)
    esquema = pa.schema([(c, _TIPOS_PG_A_ARROW.get(t, pa.string())) for c, t in columnas_pg])
    destino = BRONCE / f"{tabla}.parquet"
    temporal = destino.with_suffix(".parquet.tmp")
    seleccion = ", ".join(_expresion(c, t) for c, t in columnas_pg)
    sql = f'SELECT {seleccion} FROM {ESQUEMA_AACT}."{tabla}"'
    if limite:
        sql += f" LIMIT {int(limite)}"

    inicio = time.time()
    n = 0
    with conexion.cursor(name=f"cur_{tabla}") as cur:  # cursor del lado del servidor
        cur.itersize = TAMANIO_BLOQUE
        cur.execute(sql)
        with pq.ParquetWriter(temporal, esquema, compression="zstd") as escritor:
            while filas := cur.fetchmany(TAMANIO_BLOQUE):
                columnas = list(zip(*filas))
                lote = pa.record_batch(
                    [pa.array(col, type=campo.type) for col, campo in zip(columnas, esquema)],
                    schema=esquema,
                )
                escritor.write_batch(lote)
                n += len(filas)
    conexion.commit()  # cierra la transacción del cursor con nombre
    temporal.replace(destino)
    return {
        "tabla": tabla,
        "renglones": n,
        "columnas": len(esquema),
        "segundos": round(time.time() - inicio, 1),
        "archivo": destino.name,
        "sha256": sha256_archivo(destino),
    }


def fecha_actualizacion_aact(conexion) -> str:
    with conexion.cursor() as cur:
        cur.execute(f"SELECT max(updated_at) FROM {ESQUEMA_AACT}.studies")
        return cur.fetchone()[0].isoformat()


def extraer(tablas: list[str] | None = None, limite: int | None = None) -> dict:
    tablas = tablas or TABLAS_AACT
    ruta_manifiesto = BRONCE / "manifiesto.json"
    manifiesto = json.loads(ruta_manifiesto.read_text()) if ruta_manifiesto.exists() else {}
    manifiesto.setdefault("tablas", {})

    with conectar() as conexion:
        manifiesto["fecha_extraccion_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifiesto["aact_max_updated_at"] = fecha_actualizacion_aact(conexion)
        manifiesto["limite"] = limite
        for tabla in tablas:
            info = extraer_tabla(conexion, tabla, limite)
            manifiesto["tablas"][tabla] = info
            print(f"{tabla:<24} {info['renglones']:>10,} renglones  {info['columnas']:>3} col  {info['segundos']:>7}s", flush=True)
            ruta_manifiesto.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False))
    return manifiesto


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tablas", nargs="*", help="Tablas a extraer (por omisión, todas)")
    parser.add_argument("--limite", type=int, default=None, help="Renglones máximos por tabla (pruebas)")
    parser.add_argument("--verificar", action="store_true", help="Verifica los SHA-256 de data/bronze contra reportes/manifiesto_bronce.json")
    args = parser.parse_args()
    if args.verificar:
        verificados = verificar_instantanea()
        print(f"OK: {len(verificados)} tablas verificadas contra reportes/manifiesto_bronce.json")
        return
    extraer(args.tablas or None, args.limite)


if __name__ == "__main__":
    main()
