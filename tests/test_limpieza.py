import pandas as pd
import pyarrow as pa
import pytest

from augurium import config as cfg
from augurium import limpieza
from augurium.registro import RegistroPasos


@pytest.mark.parametrize(
    "texto,anios",
    [
        ("18 Years", 18.0),
        ("1 Year", 1.0),
        ("6 Months", 0.5),
        ("1 Month", 1 / 12),
        ("2 Weeks", 14 / 365.25),
        ("1 Day", 1 / 365.25),
        ("12 Hours", 12 / (365.25 * 24)),
        ("30 Minutes", 30 / (365.25 * 24 * 60)),
    ],
)
def test_edad_en_anios(texto, anios):
    assert limpieza.edad_en_anios(pd.Series([texto]))[0] == pytest.approx(anios)


def test_edad_faltante_o_no_reconocida_queda_faltante():
    r = limpieza.edad_en_anios(pd.Series([None, "N/A", "adult"]))
    assert r.isna().all()


def test_homologar_categoria():
    s = pd.Series(["PHASE1/PHASE2", " phase2 ", "NA", None, "", "mesh-list"])
    r = limpieza.homologar_categoria(s).tolist()
    assert r == ["PHASE1_PHASE2", "PHASE2", cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_FALTANTE,
                 cfg.CATEGORIA_FALTANTE, "MESH_LIST"]


def test_limpiar_texto():
    r = limpieza.limpiar_texto(pd.Series(["  hola ", "", "   ", None]))
    assert r[0] == "hola" and r[1:].isna().all()


def _tabla_arrow(datos: dict) -> pd.DataFrame:
    return pa.table(datos).to_pandas(types_mapper=pd.ArrowDtype)


def test_limpiar_tabla_conserva_renglones_y_registra():
    import datetime as dt
    df = _tabla_arrow({
        "nct_id": ["NCT1", "NCT2", "NCT3"],
        "start_date": pa.array([dt.date(2010, 1, 1), dt.date(2012, 1, 1), None], pa.date32()),
        "completion_date": pa.array([dt.date(2011, 1, 1), dt.date(2011, 1, 1), None], pa.date32()),
        "phase": ["PHASE2", "NA", None],
        "why_stopped": [" low accrual ", "", None],
        "enrollment": pa.array([10, None, 5], pa.int64()),
        "has_dmc": pa.array([True, None, False]),
    })
    reg = RegistroPasos("prueba")
    r = limpieza.limpiar_tabla("studies", df, reg)
    assert len(r) == 3
    assert (reg.tabla()["n_eliminados"] == 0).all()
    assert str(r["start_date"].dtype) == "datetime64[ns]"
    assert str(r["enrollment"].dtype) == "Int64" and str(r["has_dmc"].dtype) == "boolean"
    assert r["phase"].tolist() == ["PHASE2", cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_FALTANTE]
    assert r["why_stopped"][0] == "low accrual" and r["why_stopped"][1:].isna().all()
    assert r["fechas_inconsistentes"].tolist() == [False, True, False]


def test_vocabulario_terminacion():
    s = pd.Series(["The study was terminated early.", "Determinate dose", None, "Slow Accrual noted", "Closed prematurely."])
    assert limpieza.contiene_vocabulario_terminacion(s).tolist() == [True, False, False, True, True]
    q = limpieza.quitar_vocabulario_terminacion(s)
    assert q[0] == "The study was early." and q[1] == "Determinate dose" and q[3] == "noted"
    assert not limpieza.contiene_vocabulario_terminacion(q).any()

    con_oraciones = pd.Series(["Phase 2 trial. This study was terminated due to low accrual. Primary endpoint is OS."])
    sin_oracion = limpieza.quitar_vocabulario_terminacion(con_oraciones, quitar_oracion=True)
    assert sin_oracion[0] == "Phase 2 trial. Primary endpoint is OS."
    assert not limpieza.contiene_vocabulario_terminacion(sin_oracion).any()


def test_edades_y_primary_completion_inconsistentes():
    import datetime as dt
    el = _tabla_arrow({
        "nct_id": ["NCT1", "NCT2", "NCT3"],
        "minimum_age": ["65 Years", "18 Years", None],
        "maximum_age": ["18 Years", "65 Years", "50 Years"],
        "gender": ["ALL", None, "FEMALE"],
    })
    r_el = limpieza.limpiar_tabla("eligibilities", el, RegistroPasos("prueba_el"))
    assert r_el["edades_inconsistentes"].tolist() == [True, False, False]

    st = _tabla_arrow({
        "nct_id": ["NCT1", "NCT2"],
        "start_date": pa.array([dt.date(2015, 1, 1), dt.date(2015, 1, 1)], pa.date32()),
        "completion_date": pa.array([dt.date(2016, 1, 1), dt.date(2016, 1, 1)], pa.date32()),
        "primary_completion_date": pa.array([dt.date(2014, 1, 1), dt.date(2015, 6, 1)], pa.date32()),
    })
    r_st = limpieza.limpiar_tabla("studies", st, RegistroPasos("prueba_st"))
    assert r_st["primary_completion_inconsistente"].tolist() == [True, False]


def test_remite_a_descripcion():
    p = limpieza.PATRON_REMITE_A_DESCRIPCION
    assert p.search("See termination reason in detailed description.")
    assert not p.search("Low accrual")
