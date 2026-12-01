"""Pruebas unitarias de la capa oro (`augurium.oro`)."""

import pandas as pd
import pytest

from augurium import config as cfg
from augurium import limpieza, oro


def _tablas_sinteticas() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    cohorte = pd.DataFrame({
        "nct_id": ["NCT002", "NCT001", "NCT003"],
        "terminado": pd.Series([1, 0, 0], dtype="int8"),
        "pais_principal": ["United States", "France", "Germany"],
        "conjunto": ["prueba", "entrenamiento", "entrenamiento"],
    })
    tablas = {
        "studies": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002", "NCT003"],
            "study_type": pd.Series(["INTERVENTIONAL", "INTERVENTIONAL", "OBSERVATIONAL"], dtype="string"),
            "phase": pd.Series(["PHASE2", "PHASE3", cfg.CATEGORIA_NO_APLICA], dtype="string"),
            "enrollment": pd.Series([100, 20, pd.NA], dtype="Int64"),
            "enrollment_type": pd.Series(["ACTUAL", "ACTUAL", "ANTICIPATED"], dtype="string"),
            "number_of_arms": pd.Series([2, 3, pd.NA], dtype="Int64"),
            "number_of_groups": pd.Series([pd.NA, pd.NA, 1], dtype="Int64"),
            "has_dmc": pd.Series([True, False, pd.NA], dtype="boolean"),
            "has_expanded_access": pd.Series([False, False, False], dtype="boolean"),
            "is_fda_regulated_drug": pd.Series([True, pd.NA, False], dtype="boolean"),
            "is_fda_regulated_device": pd.Series([False, False, pd.NA], dtype="boolean"),
            "plan_to_share_ipd": pd.Series(["YES", "NO", cfg.CATEGORIA_FALTANTE], dtype="string"),
            "source_class": pd.Series(["INDUSTRY", "OTHER", "NIH"], dtype="string"),
            "study_first_submitted_date": pd.to_datetime(["2010-01-11", "2015-01-01", "2012-03-01"]),
            "start_date": pd.to_datetime(["2010-01-01", "2015-01-11", "2012-03-01"]),
            "completion_date": pd.to_datetime(["2011-01-01", "2014-12-01", "2013-03-01"]),
            "brief_title": pd.Series(["Drug A trial", "Trial terminated early", "Cohort study"], dtype="string"),
            "official_title": pd.Series(["Official A", "Official B", "Official C"], dtype="string"),
            "why_stopped": pd.Series([pd.NA, "Slow accrual", pd.NA], dtype="string"),
            "fechas_inconsistentes": pd.Series([False, True, False], dtype="boolean"),
        }),
        "eligibilities": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002", "NCT003"],
            "gender": pd.Series(["ALL", "FEMALE", "ALL"], dtype="string"),
            "sampling_method": pd.Series([cfg.CATEGORIA_FALTANTE, cfg.CATEGORIA_FALTANTE, "PROBABILITY_SAMPLE"], dtype="string"),
            "minimum_age": pd.Series([18.0, 65.0, 20.0], dtype="Float64"),
            "maximum_age": pd.Series([65.0, 18.0, pd.NA], dtype="Float64"),
            "healthy_volunteers": pd.Series([False, True, pd.NA], dtype="boolean"),
            "adult": pd.Series([True, True, True], dtype="boolean"),
            "child": pd.Series([False, False, False], dtype="boolean"),
            "older_adult": pd.Series([True, False, True], dtype="boolean"),
            "criteria": pd.Series([
                "Inclusion Criteria:\n- Age >= 18\n- Confirmed diagnosis\nExclusion Criteria:\n- Pregnancy",
                "Study was terminated due to poor accrual.",
                pd.NA,
            ], dtype="string"),
            "edades_inconsistentes": pd.Series([False, True, False], dtype="boolean"),
        }),
        "designs": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002"],
            "allocation": pd.Series(["RANDOMIZED", "NON_RANDOMIZED"], dtype="string"),
            "intervention_model": pd.Series(["PARALLEL", "SINGLE_GROUP"], dtype="string"),
            "observational_model": pd.Series([cfg.CATEGORIA_FALTANTE, cfg.CATEGORIA_FALTANTE], dtype="string"),
            "primary_purpose": pd.Series(["TREATMENT", "PREVENTION"], dtype="string"),
            "time_perspective": pd.Series([cfg.CATEGORIA_FALTANTE, cfg.CATEGORIA_FALTANTE], dtype="string"),
            "masking": pd.Series(["DOUBLE", "NONE"], dtype="string"),
            "subject_masked": pd.Series([True, False], dtype="boolean"),
            "caregiver_masked": pd.Series([False, pd.NA], dtype="boolean"),
            "investigator_masked": pd.Series([True, False], dtype="boolean"),
            "outcomes_assessor_masked": pd.Series([pd.NA, False], dtype="boolean"),
        }),
        "responsible_parties": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002"],
            "responsible_party_type": pd.Series(["SPONSOR", "PRINCIPAL_INVESTIGATOR"], dtype="string"),
        }),
        "brief_summaries": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002", "NCT003"],
            "description": pd.Series(["Summary 1", "Summary stopped early.", "Summary 3"], dtype="string"),
        }),
        "detailed_descriptions": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002", "NCT003"],
            "description": pd.Series([
                "Detailed protocol description.",
                "Design details. The study was terminated prematurely due to low accrual. Endpoints follow.",
                "Observational follow-up.",
            ], dtype="string"),
        }),
        "facilities": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT002"],
            "country": ["France", "Germany", "United States"],
        }),
        "countries": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT001", "NCT002"],
            "name": ["France", "Germany", "Spain", "United States"],
            "removed": [False, False, True, False],
        }),
        "sponsors": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT002"],
            "agency_class": ["INDUSTRY", "OTHER", "NIH"],
            "lead_or_collaborator": ["LEAD", "COLLABORATOR", "LEAD"],
        }),
        "interventions": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT002"],
            "intervention_type": ["DRUG", "BIOLOGICAL", "DEVICE"],
        }),
        "design_groups": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT002"],
            "group_type": ["EXPERIMENTAL", "PLACEBO_COMPARATOR", "ACTIVE_COMPARATOR"],
        }),
        "design_outcomes": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT002"],
            "outcome_type": ["PRIMARY", "SECONDARY", "OTHER"],
        }),
        "browse_conditions": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001"],
            "mesh_type": ["MESH_LIST", "MESH_ANCESTOR"],
        }),
        "overall_officials": pd.DataFrame({
            "nct_id": ["NCT001", "NCT002"],
            "role": ["PRINCIPAL_INVESTIGATOR", "STUDY_DIRECTOR"],
        }),
        "keywords": pd.DataFrame({
            "nct_id": ["NCT001", "NCT001", "NCT002"],
            "name": ["beta", "alpha", "terminated"],
        }),
    }
    return cohorte, tablas


def test_normalizar_booleanos_a_categoria():
    df = pd.DataFrame({"flag": pd.Series([True, False, pd.NA], dtype="boolean"), "x": [1, 2, 3]})
    r = oro.normalizar_booleanos_a_categoria(df)
    assert r["flag"].tolist() == ["TRUE", "FALSE", cfg.CATEGORIA_FALTANTE]
    assert r["x"].tolist() == [1, 2, 3]


def test_agregadores_vacios_devuelven_esquema():
    for fn, cols in (
        (oro.agregar_facilities, ["nct_id", "country"]),
        (oro.agregar_countries, ["nct_id", "name", "removed"]),
        (oro.agregar_sponsors, ["nct_id", "agency_class", "lead_or_collaborator"]),
        (oro.agregar_interventions, ["nct_id", "intervention_type"]),
        (oro.agregar_design_groups, ["nct_id", "group_type"]),
        (oro.agregar_design_outcomes, ["nct_id", "outcome_type"]),
        (oro.agregar_browse_conditions, ["nct_id", "mesh_type"]),
        (oro.agregar_overall_officials, ["nct_id", "role"]),
        (oro.agregar_keywords, ["nct_id", "name"]),
    ):
        res = fn(pd.DataFrame(columns=cols))
        assert res.empty and "nct_id" in res.columns


def test_construir_tabla_oro_replicacion():
    cohorte, tablas = _tablas_sinteticas()
    df, reg = oro.construir_tabla_oro(cohorte, tablas, libre_de_fuga=False)

    assert len(df) == 3
    assert df["nct_id"].tolist() == ["NCT001", "NCT002", "NCT003"]
    assert (reg.tabla()["n_eliminados"].dropna() == 0).all()

    fila1 = df.set_index("nct_id").loc["NCT001"]
    fila2 = df.set_index("nct_id").loc["NCT002"]
    fila3 = df.set_index("nct_id").loc["NCT003"]

    # Agregaciones 1:n
    assert fila1["n_sitios"] == 2 and fila1["es_multicentrico"] == "TRUE"
    assert fila1["n_paises"] == 2  # Spain tenía removed=True
    assert fila1["patrocinador_principal_clase"] == "INDUSTRY" and fila1["n_colaboradores"] == 1
    assert fila1["n_intervenciones"] == 2 and fila1["n_interv_drug"] == 1 and fila1["n_interv_biological"] == 1
    assert fila1["tiene_placebo"] == "TRUE" and fila1["n_desenlaces_primarios"] == 1
    assert fila1["texto_palabras_clave"] == "alpha; beta"
    assert fila1["n_enmascarados"] == 2
    assert fila1["n_criterios_inclusion"] == 2 and fila1["n_criterios_exclusion"] == 1
    assert fila1["enrollment_por_sitio"] == pytest.approx(50.0)
    assert fila1["duracion_planeada_dias"] == pytest.approx(365.0)
    assert fila1["rango_edad"] == pytest.approx(47.0)

    # Inconsistencias enmascaradas a NA
    assert pd.isna(fila2["duracion_planeada_dias"])
    assert pd.isna(fila2["rango_edad"])

    # Estudio sin filas en tablas 1:1 / 1:n rellenado correctamente
    assert fila3["n_sitios"] == 0 and fila3["n_intervenciones"] == 0
    assert fila3["allocation"] == cfg.CATEGORIA_FALTANTE
    assert fila3["has_dmc"] == cfg.CATEGORIA_FALTANTE
    assert fila3["patrocinador_principal_clase"] == cfg.CATEGORIA_FALTANTE


def test_construir_tabla_oro_libre_de_fuga():
    cohorte, tablas = _tablas_sinteticas()
    df, _ = oro.construir_tabla_oro(cohorte, tablas, libre_de_fuga=True, quitar_oracion_fuga=True)

    assert len(df) == 3
    assert set(cfg.COLUMNAS_FUGA_TEMPORAL).isdisjoint(df.columns)
    for col in oro.COLUMNAS_TEXTO_ORO:
        if col in df:
            assert not limpieza.contiene_vocabulario_terminacion(df[col]).any()

    # La oración con fuga en NCT002 se eliminó conservando el resto del texto
    desc2 = df.set_index("nct_id").loc["NCT002", "texto_descripcion_detallada"]
    assert desc2 == "Design details. Endpoints follow."
