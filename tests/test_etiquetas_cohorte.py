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
