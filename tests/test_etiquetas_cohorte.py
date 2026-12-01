import pandas as pd
import pytest

from augurium import cohorte, etiquetas


@pytest.mark.parametrize(
    "motivo,esperado",
    [
        ("Slow accrual", 1),
        ("Poor enrollment", 1),
        ("low enrolment", 1),
        ("Difficulty recruiting patients", 1),
        ("Recruitment challenges", 1),
        ("insufficient participants", 1),
        ("Lack of patients", 1),
        ("Low participation", 1),
        ("Sponsor decision", 0),
        ("Futility at interim analysis", 0),
        ("Safety concerns", 0),
        ("Funding ended", 0),
    ],
)
def test_reglas_bajo_reclutamiento(motivo, esperado):
    assert etiquetas.es_bajo_reclutamiento(pd.Series([motivo])).iloc[0] == esperado


def test_motivo_vacio_es_faltante():
    r = etiquetas.es_bajo_reclutamiento(pd.Series([None, "  ", "slow accrual"]))
    assert r.isna().tolist() == [True, True, False]


def test_etiqueta_analisis2_excluye_otros_motivos():
    c = pd.DataFrame({
        "nct_id": list("abcde"),
        "terminado": [1, 1, 1, 0, 0],
        "why_stopped": ["poor accrual", "sponsor decision", None, None, None],
    })
    e = etiquetas.etiqueta_analisis2(c)
    assert e["nct_id"].tolist() == ["a", "d", "e"]
    assert e["bajo_reclutamiento"].tolist() == [1, 0, 0]
    assert e.attrs == {"excluidos_otro_motivo": 1, "excluidos_sin_motivo": 1}


def test_validar_reglas_con_consenso():
    anot = pd.DataFrame({
        "nct_id": ["1", "2", "3", "4"],
        "why_stopped": ["slow accrual", "sponsor decision", "poor enrollment", "futility"],
        "bajo_reclutamiento_magno": [1, 0, 1, 0],
        "bajo_reclutamiento_ibrahim": [1, 0, 1, 1],
    })
    parcial = etiquetas.validar_reglas(anot)
    assert parcial["n_desacuerdos"] == 1 and "precision_reglas" not in parcial
    final = etiquetas.validar_reglas(anot, pd.Series({"4": 0}))
    assert final["precision_reglas"] == 1.0 and final["sensibilidad_reglas"] == 1.0


def test_pais_principal_desempate_y_respaldo():
    fac = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "nct_id": ["A", "A", "A", "A", "B"],
        "country": ["Mexico", "Spain", "Spain", "Mexico", "France"],
    })
    cty = pd.DataFrame({"id": [1, 2], "nct_id": ["C", "C"], "name": ["Italy", "Peru"], "removed": [False, False]})
    p = cohorte.pais_principal(fac, cty).set_index("nct_id")
    assert p.loc["A", "pais_principal"] == "Mexico"  # empate 2-2, Mexico listado primero
    assert p.loc["B", "pais_principal"] == "France"
    assert p.loc["C", "pais_principal"] == "Italy" and p.loc["C", "fuente_pais"] == "countries"


def test_flujo_arbitraje_ciego_y_particiones_a2(tmp_path):
    dir_et = tmp_path / "etiquetado"
    dir_rep = tmp_path / "reportes"
    dir_et.mkdir()

    # 1. Anotación incompleta detectada sin excepción abrupta
    pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3", "NCT4"],
        "why_stopped": ["Slow accrual", "Sponsor decision", "Poor enrollment", "Safety"],
        "bajo_reclutamiento": [1, 0, "", 0],
    }).to_csv(dir_et / "muestra_magno.csv", index=False)
    pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3", "NCT4"],
        "why_stopped": ["Slow accrual", "Sponsor decision", "Poor enrollment", "Safety"],
        "bajo_reclutamiento": [1, 0, 1, 0],
    }).to_csv(dir_et / "muestra_ibrahim.csv", index=False)

    r0 = etiquetas.ejecutar_flujo_arbitraje(dir_etiquetado=dir_et, dir_reportes=dir_rep)
    assert r0["estado"] == "anotaciones_incompletas" and r0["faltantes"] == 1

    # 2. Ambos anotadores completan con 1 desacuerdo en NCT4 -> genera desacuerdos.csv ciego
    pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3", "NCT4"],
        "why_stopped": ["Slow accrual", "Sponsor decision", "Poor enrollment", "Safety"],
        "bajo_reclutamiento": [1, 0, 1, 0],
    }).to_csv(dir_et / "muestra_magno.csv", index=False)
    pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3", "NCT4"],
        "why_stopped": ["Slow accrual", "Sponsor decision", "Poor enrollment", "Safety"],
        "bajo_reclutamiento": [1, 0, 1, 1],
    }).to_csv(dir_et / "muestra_ibrahim.csv", index=False)

    # Mínimo 10 filas de acuerdo adicionales para superar kappa >= 0.80
    filas_extra_m = pd.DataFrame({
        "nct_id": [f"NCTX{i}" for i in range(12)],
        "why_stopped": ["Low accrual" if i % 2 == 0 else "Funding ended" for i in range(12)],
        "bajo_reclutamiento": [1 if i % 2 == 0 else 0 for i in range(12)],
    })
    pd.concat([pd.read_csv(dir_et / "muestra_magno.csv"), filas_extra_m], ignore_index=True).to_csv(
        dir_et / "muestra_magno.csv", index=False
    )
    pd.concat([pd.read_csv(dir_et / "muestra_ibrahim.csv"), filas_extra_m], ignore_index=True).to_csv(
        dir_et / "muestra_ibrahim.csv", index=False
    )

    r1 = etiquetas.ejecutar_flujo_arbitraje(dir_etiquetado=dir_et, dir_reportes=dir_rep)
    assert r1["estado"] == "pendiente_consenso" and r1["n_desacuerdos"] == 1
    desac_df = pd.read_csv(dir_et / "desacuerdos.csv")
    assert "regla" not in desac_df.columns  # arbitraje estrictamente ciego

    # 3. Omar resuelve el desacuerdo en consenso=0 -> valida reglas y guarda reportes
    desac_df["consenso"] = [0]
    desac_df.to_csv(dir_et / "desacuerdos.csv", index=False)

    ruta_oro = tmp_path / "tabla_rep.parquet"
    pd.DataFrame({
        "nct_id": [f"NCT{i:04d}" for i in range(30)],
        "terminado": [1] * 12 + [0] * 18,
        "why_stopped": ["Slow accrual"] * 10 + ["Safety"] * 2 + [None] * 18,
    }).to_parquet(ruta_oro, index=False)

    r2 = etiquetas.ejecutar_flujo_arbitraje(
        dir_etiquetado=dir_et, dir_reportes=dir_rep, ruta_cohorte_oro=ruta_oro
    )
    assert r2["estado"] == "validado" and r2["aceptadas"] is True
    assert (dir_rep / "validacion_etiquetas_a2.csv").exists()
    assert (dir_rep / "particiones_analisis2.parquet").exists()
