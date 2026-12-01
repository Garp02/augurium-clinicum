"""Pruebas unitarias del cubo OLAP y exploración multidimensional (`augurium.exploracion`)."""

import numpy as np
import pandas as pd
import pytest

from augurium import config as cfg
from augurium import exploracion as exp


def _tabla_oro_sintetica() -> pd.DataFrame:
    return pd.DataFrame({
        "nct_id": [f"NCT{i:04d}" for i in range(1, 13)],
        "terminado": pd.Series([1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0], dtype="int8"),
        "why_stopped": pd.Series([
            "Slow accrual", pd.NA, "Safety issue", pd.NA, pd.NA, pd.NA,
            "Poor recruitment", pd.NA, pd.NA, pd.NA, pd.NA, pd.NA,
        ], dtype="string"),
        "study_type": pd.Series([
            "INTERVENTIONAL", "INTERVENTIONAL", "INTERVENTIONAL", "INTERVENTIONAL",
            "INTERVENTIONAL", "INTERVENTIONAL", "INTERVENTIONAL", "INTERVENTIONAL",
            "OBSERVATIONAL", "OBSERVATIONAL", "OBSERVATIONAL", "OBSERVATIONAL",
        ], dtype="string"),
        "phase": pd.Series([
            "PHASE2", "PHASE2", "PHASE2", "PHASE3",
            "PHASE3", "PHASE3", "PHASE1", "PHASE1",
            cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_NO_APLICA,
        ], dtype="string"),
        "allocation": pd.Series([
            "RANDOMIZED", "RANDOMIZED", "NON_RANDOMIZED", "RANDOMIZED",
            "RANDOMIZED", "RANDOMIZED", "NON_RANDOMIZED", "NON_RANDOMIZED",
            cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_FALTANTE, cfg.CATEGORIA_FALTANTE,
        ], dtype="string"),
        "patrocinador_principal_clase": pd.Series([
            "INDUSTRY", "INDUSTRY", "INDUSTRY", "INDUSTRY",
            "NIH", "NIH", "OTHER", "OTHER",
            "OTHER", "INDUSTRY", "FED", "OTHER",
        ], dtype="string"),
        "pais_principal": pd.Series([
            "United States", "United States", "France", "Germany",
            "United States", "Canada", "United States", "Spain",
            "France", "United States", "United States", "Germany",
        ], dtype="string"),
        "n_paises": pd.Series([1, 3, 1, 5, 1, 2, 1, 1, 1, 2, 1, 1], dtype="Int64"),
        "n_sitios": pd.Series([1, 8, 2, 25, 1, 4, 1, 3, 1, 6, 2, 0], dtype="Int64"),
        "es_multicentrico": pd.Series([
            "FALSE", "TRUE", "TRUE", "TRUE", "FALSE", "TRUE",
            "FALSE", "TRUE", "FALSE", "TRUE", "TRUE", "FALSE",
        ], dtype="string"),
        "enrollment": pd.Series([25, 120, 40, 600, 80, 150, 18, 45, 300, 35, 1200, pd.NA], dtype="Int64"),
        "anio_inicio": pd.Series([
            2002, 2004, 2007, 2008, 2011, 2013, 2014, 2016, 2003, 2017, 2012, 2018,
        ], dtype="Int64"),
        "mes_inicio": pd.Series([1, 5, 8, 11, 2, 6, 10, 3, 7, 12, 4, 9], dtype="Int64"),
        "duracion_planeada_dias": pd.Series([
            300.0, 720.0, 400.0, 1100.0, 500.0, 650.0, 250.0, 365.0, 900.0, 200.0, 800.0, np.nan,
        ], dtype="Float64"),
        "n_criterios_inclusion": pd.Series([3, 4, 6, 5, 2, 3, 4, 3, 2, 5, 3, 0], dtype="Int64"),
        "n_criterios_exclusion": pd.Series([5, 4, 8, 6, 3, 4, 5, 2, 1, 7, 2, 0], dtype="Int64"),
    })


def test_preparar_dimensiones_olap():
    df = exp.preparar_dimensiones_olap(_tabla_oro_sintetica())
    assert df.loc[0, "periodo_inicio"] == "2000-2004"
    assert df.loc[2, "periodo_inicio"] == "2005-2009"
    assert df.loc[0, "trimestre_inicio"] == "2002-T1"
    assert df.loc[2, "trimestre_inicio"] == "2007-T3"
    assert df.loc[0, "region_eeuu"] == "EEUU" and df.loc[2, "region_eeuu"] == "FUERA_EEUU"
    assert df.loc[0, "alcance_geografico"] == "UNINACIONAL" and df.loc[1, "alcance_geografico"] == "MULTINACIONAL"
    assert df.loc[0, "sector_patrocinio"] == "INDUSTRIA"
    assert df.loc[4, "sector_patrocinio"] == "PUBLICO_GUBERNAMENTAL"
    assert df.loc[6, "sector_patrocinio"] == "ACADEMICO_U_OTRO"
    assert df.loc[0, "tramo_sitios"] == "1" and df.loc[3, "tramo_sitios"] == "21+"
    assert df.loc[11, "tramo_enrollment"] == "0_O_MISSING"


def test_cubo_agregar_conserva_totales_y_calcula_lift_y_a2():
    cubo = exp.CuboOLAP(_tabla_oro_sintetica())
    glob = cubo.agregar()
    assert len(glob) == 1
    assert glob.loc[0, "n_estudios"] == 12
    assert glob.loc[0, "n_terminados"] == 4
    assert glob.loc[0, "tasa_terminacion"] == pytest.approx(4 / 12, abs=1e-4)
    assert glob.loc[0, "lift_terminacion"] == pytest.approx(1.0, abs=1e-4)
    # 2 bajo reclutamiento (NCT0001, NCT0007); 1 otro motivo (NCT0003); 1 sin motivo (NCT0010); 8 completados -> den=10
    assert glob.loc[0, "n_bajo_reclutamiento"] == 2
    assert glob.loc[0, "tasa_bajo_reclutamiento"] == pytest.approx(2 / 10, abs=1e-4)

    por_fase = cubo.agregar("phase")
    assert por_fase["n_estudios"].sum() == 12
    assert por_fase["n_terminados"].sum() == 4
    f2 = por_fase.set_index("phase").loc["PHASE2"]
    assert f2["n_estudios"] == 3 and f2["n_terminados"] == 2
    assert f2["lift_terminacion"] == pytest.approx((2 / 3) / (4 / 12), abs=1e-3)


def test_roll_up_y_drill_down_jerarquia_tiempo_y_diseno():
    cubo = exp.CuboOLAP(_tabla_oro_sintetica())

    # Drill-down en jerarquía tiempo: periodo -> año -> trimestre
    dims1, t1 = cubo.drill_down(["periodo_inicio"], "tiempo")
    assert dims1 == ["anio_inicio"]
    assert t1["n_estudios"].sum() == 12

    dims2, t2 = cubo.drill_down(dims1, "tiempo")
    assert dims2 == ["trimestre_inicio"]
    assert t2["n_estudios"].sum() == 12

    with pytest.raises(ValueError):
        cubo.drill_down(dims2, "tiempo")

    # Roll-up de regreso: trimestre -> año -> periodo -> total global
    dims_up1, u1 = cubo.roll_up(dims2, "tiempo")
    assert dims_up1 == ["anio_inicio"] and u1["n_estudios"].sum() == 12

    dims_up2, u2 = cubo.roll_up(dims_up1, "anio_inicio")
    assert dims_up2 == ["periodo_inicio"] and u2["n_estudios"].sum() == 12

    dims_up3, u3 = cubo.roll_up(dims_up2, "periodo_inicio")
    assert dims_up3 == [] and len(u3) == 1 and u3.loc[0, "n_estudios"] == 12


def test_slice_y_dice_preservan_referencia_global():
    cubo = exp.CuboOLAP(_tabla_oro_sintetica())
    tasa_global = cubo.tasa_referencia_global

    sub_inter = cubo.slice_cubo("study_type", "INTERVENTIONAL")
    assert len(sub_inter) == 8
    assert sub_inter.tasa_referencia_global == pytest.approx(tasa_global)

    sub_dice = cubo.dice_cubo({
        "phase": ["PHASE2", "PHASE3"],
        "n_sitios": lambda s: s >= 2,
    })
    assert len(sub_dice) == 4
    assert set(sub_dice.datos["phase"].unique()).issubset({"PHASE2", "PHASE3"})
    assert (sub_dice.datos["n_sitios"] >= 2).all()

    sub_vacio = cubo.slice_cubo("phase", "INEXISTENTE")
    assert len(sub_vacio) == 0
    assert sub_vacio.agregar("study_type").empty


def test_pivote_y_generacion_reportes(tmp_path):
    df = _tabla_oro_sintetica()
    cubo = exp.CuboOLAP(df)
    mat = cubo.pivote("phase", "sector_patrocinio", medida="tasa_terminacion", min_estudios=1)
    assert "PHASE2" in mat.index and "INDUSTRIA" in mat.columns
    assert mat.loc["PHASE2", "INDUSTRIA"] == pytest.approx(2 / 3, abs=1e-4)

    vistas = exp.generar_reportes_olap(df, dir_reportes=tmp_path, min_estudios=1)
    assert "por_fase" in vistas and "pivote_fase_patrocinador" in vistas
    assert (tmp_path / "olap_por_fase.csv").exists()
    assert (tmp_path / "figuras" / "olap_tasa_por_fase.png").exists()
    assert (tmp_path / "figuras" / "olap_heatmap_fase_sector.png").exists()
