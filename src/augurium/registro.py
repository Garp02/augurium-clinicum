"""Registro de conteos antes y después de cada operación de selección, limpieza o unión.

La propuesta exige registrar el número de renglones antes y después de cada paso
(secciones 3.3.1, 3.3.2 y 3.3.4). `RegistroPasos` acumula esos conteos y los guarda en
`reportes/` para que el artículo cite una salida y no un número escrito a mano.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from augurium.config import REPORTES


@dataclass
class RegistroPasos:
    nombre: str
    pasos: list[dict] = field(default_factory=list)

    def anotar(self, paso: str, df: pd.DataFrame, n_antes: int | None = None,
               columna_objetivo: str | None = None, nota: str = "") -> pd.DataFrame:
        """Anota el paso y devuelve `df` sin cambios, para encadenar."""
        n_antes = self.pasos[-1]["n_despues"] if n_antes is None and self.pasos else n_antes
        fila = {
            "paso": paso,
            "n_antes": n_antes,
            "n_despues": len(df),
            "n_eliminados": None if n_antes is None else n_antes - len(df),
        }
        if columna_objetivo is not None and columna_objetivo in df:
            fila["n_positivos"] = int(df[columna_objetivo].sum())
            fila["prop_positivos"] = round(float(df[columna_objetivo].mean()), 4) if len(df) else None
        fila["nota"] = nota
        self.pasos.append(fila)
        return df

    def tabla(self) -> pd.DataFrame:
        return pd.DataFrame(self.pasos)

    def guardar(self) -> None:
        REPORTES.mkdir(parents=True, exist_ok=True)
        self.tabla().to_csv(REPORTES / f"conteos_{self.nombre}.csv", index=False)


def verificar_un_renglon_por_estudio(df: pd.DataFrame, n_esperado: int | None = None,
                                     clave: str = "nct_id") -> None:
    """Verificación posterior a cada unión (3.3.4)."""
    duplicados = df[clave].duplicated().sum()
    if duplicados:
        raise AssertionError(f"{duplicados} identificadores {clave} repetidos")
    if n_esperado is not None and len(df) != n_esperado:
        raise AssertionError(f"Se esperaban {n_esperado} estudios y hay {len(df)}")
