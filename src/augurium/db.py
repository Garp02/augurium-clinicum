"""Conexión a AACT (PostgreSQL). Las credenciales se leen de variables de entorno o de `.env`."""

from __future__ import annotations

import os
import psycopg
from dotenv import load_dotenv
from augurium.config import RAIZ

_VARIABLES = ("AACT_HOST", "AACT_PORT", "AACT_DB", "AACT_USER", "AACT_PASSWORD")


def _credenciales() -> dict[str, str]:
    load_dotenv(RAIZ / ".env")
    faltantes = [v for v in _VARIABLES if not os.environ.get(v)]
    if faltantes:
        raise RuntimeError(
            f"Faltan variables de entorno {faltantes}. Copia .env.example a .env y llénalo "
            "con tu cuenta de AACT (https://aact.ctti-clinicaltrials.org/users/sign_up)."
        )
    return {v: os.environ[v] for v in _VARIABLES}


def conectar() -> psycopg.Connection:
    """Abre una conexión de solo lectura a AACT."""
    c = _credenciales()
    conexion = psycopg.connect(
        host = c["AACT_HOST"],
        port = c["AACT_PORT"],
        dbname = c["AACT_DB"],
        user = c["AACT_USER"],
        password = c["AACT_PASSWORD"],
        sslmode = "require",
        connect_timeout = 30)
    conexion.read_only = True

    return conexion
