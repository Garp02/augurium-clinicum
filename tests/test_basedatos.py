"""Pruebas unitarias de `augurium.basedatos` (DuckDB sobre Parquet, H02)."""

import pandas as pd

from augurium import basedatos as bd


def test_crear_esquemas_y_calidad_sql(tmp_path):
    bronce = tmp_path / "bronze"
    oro = tmp_path / "oro"
    bronce.mkdir()
    oro.mkdir()

    pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3"],
        "overall_status": ["TERMINATED", "TERMINATED", "COMPLETED"],
        "start_date": pd.to_datetime(["2012-01-01", "2010-01-01", "2011-01-01"]),
        "completion_date": pd.to_datetime(["2011-01-01", "2011-01-01", "2012-01-01"]),
        "why_stopped": [None, "Low accrual", None],
    }).to_parquet(bronce / "studies.parquet", index=False)
    pd.DataFrame({"nct_id": ["NCT1", "NCT2", "NCT3"]}).to_parquet(bronce / "eligibilities.parquet", index=False)
    pd.DataFrame({"nct_id": ["NCT1", "NCT2", "NCT3"]}).to_parquet(bronce / "designs.parquet", index=False)
    pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3"],
        "description": ["Same protocol text.", "Same  protocol   text.", "Other protocol."],
    }).to_parquet(bronce / "detailed_descriptions.parquet", index=False)
    pd.DataFrame({"nct_id": ["NCT1", "NCT2", "NCT3"]}).to_parquet(oro / "cohorte_replicacion.parquet", index=False)

    con = bd.conectar(ruta=":memory:")
    creadas = bd.crear_esquemas(con, capas={"ctgov": bronce, "oro": oro})
    assert "studies" in creadas["ctgov"] and "cohorte_replicacion" in creadas["oro"]

    calidad = bd.ejecutar_sql(con, "60_calidad.sql").set_index("verificacion")["n"]
    assert calidad["studies: término anterior al inicio"] == 1
    assert calidad["studies: terminados sin motivo"] == 1
    assert calidad["eligibilities: nct_id repetidos"] == 0

    dups = bd.ejecutar_sql(con, "61_duplicados_descripcion.sql")
    assert len(dups) == 1 and dups.iloc[0]["n"] == 2
    con.close()
