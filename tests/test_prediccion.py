"""Pruebas unitarias del módulo de predicción prospectiva y SHAP (`augurium.prediccion`)."""

import numpy as np
import pandas as pd
import pytest

from augurium import config as cfg
from augurium import limpieza, prediccion


def _cohorte_entrenamiento_sintetica(n: int = 120, semilla: int = 19) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(semilla)
    y = np.zeros(n, dtype="int8")
    y[:30] = 1
    rng.shuffle(y)

    n_sitios = np.where(y == 1, rng.integers(1, 2, size=n), rng.integers(4, 20, size=n))
    n_exc = np.where(y == 1, rng.integers(8, 16, size=n), rng.integers(1, 4, size=n))
    fases = np.where(y == 1, "PHASE2", rng.choice(["PHASE1", "PHASE3", "PHASE4"], size=n))

    df = pd.DataFrame({
        "nct_id": [f"NCT{i:06d}" for i in range(n)],
        "terminado": pd.Series(y, dtype="int8"),
        "pais_principal": pd.Series(rng.choice(["United States", "France", "Germany"], size=n), dtype="string"),
        "study_type": pd.Series(["INTERVENTIONAL"] * n, dtype="string"),
        "phase": pd.Series(fases, dtype="string"),
        "allocation": pd.Series(rng.choice(["RANDOMIZED", "NON_RANDOMIZED"], size=n), dtype="string"),
        "patrocinador_principal_clase": pd.Series(
            np.where(y == 1, "INDUSTRY", rng.choice(["NIH", "OTHER", "INDUSTRY"], size=n)), dtype="string"
        ),
        "has_dmc": pd.Series(rng.choice(["TRUE", "FALSE"], size=n), dtype="string"),
        "minimum_age": pd.Series(rng.uniform(18, 35, size=n), dtype="Float64"),
        "maximum_age": pd.Series(rng.uniform(60, 80, size=n), dtype="Float64"),
        "n_sitios": pd.Series(n_sitios, dtype="Int64"),
        "n_paises": pd.Series(np.where(n_sitios > 5, 2, 1), dtype="Int64"),
        "n_criterios_inclusion": pd.Series(rng.integers(2, 6, size=n), dtype="Int64"),
        "n_criterios_exclusion": pd.Series(n_exc, dtype="Int64"),
        "texto_titulo_breve": pd.Series(
            ["Refractory biomarker phase 2 trial" if yi == 1 else "Standard care multi-center study" for yi in y],
            dtype="string",
        ),
        "texto_resumen_breve": pd.Series(
            ["Strict eligibility single center oncology" if yi == 1 else "Routine clinical follow-up" for yi in y],
            dtype="string",
        ),
        # Incluimos una columna prohibida para comprobar que `fit` la descarta automáticamente
        "enrollment": pd.Series(rng.integers(20, 500, size=n), dtype="Int64"),
    })

    emb = rng.normal(0, 1, size=(n, 16)).astype(np.float32)
    emb[:, 0] += y * 1.4
    return df, emb


def test_preparar_ficha_protocolo_normaliza_y_elimina_fuga():
    ficha_cruda = {
        "brief_title": "Novel kinase inhibitor trial",
        "detailed_description": "Open-label study. The study was terminated early due to low accrual. Endpoints follow.",
        "criteria": "Inclusion Criteria:\n- Age >= 18\n- ECOG 0-1\nExclusion Criteria:\n- Prior therapy\n- Active infection",
        "start_date": "2026-03-01",
        "study_first_submitted_date": "2026-02-15",
        "minimum_age": "18 Years",
        "maximum_age": "70 Years",
        "n_sitios": 1,
        "n_paises": 1,
        "has_dmc": True,
        # Campos con fuga post-registro que deben desaparecer
        "enrollment": 999,
        "why_stopped": "Slow accrual",
        "completion_date": "2027-03-01",
    }
    limpia = prediccion.preparar_ficha_protocolo(ficha_cruda)
    assert set(cfg.COLUMNAS_FUGA_TEMPORAL).isdisjoint(limpia.columns)
    assert not limpieza.contiene_vocabulario_terminacion(limpia["texto_descripcion_detallada"]).any()
    assert limpia.loc[0, "minimum_age"] == pytest.approx(18.0)
    assert limpia.loc[0, "rango_edad"] == pytest.approx(52.0)
    assert limpia.loc[0, "retraso_registro_dias"] == pytest.approx(-14.0)
    assert limpia.loc[0, "n_criterios_inclusion"] == 2 and limpia.loc[0, "n_criterios_exclusion"] == 2
    assert limpia.loc[0, "has_dmc"] == "TRUE" and limpia.loc[0, "es_multicentrico"] == "FALSE"


def test_predictor_protocolo_shap_invariancia_fuga_y_serializacion(tmp_path):
    df, emb = _cohorte_entrenamiento_sintetica(n=120)
    pred = prediccion.PredictorProtocolo(max_tfidf=25, n_componentes_pca_bert=8, min_frecuencia_cat=2, semilla=0)
    pred.fit(df, embeddings_bert=emb)

    # 1. Ninguna columna de fuga quedó registrada en el predictor
    assert set(pred.columnas_num_ + pred.columnas_cat_).isdisjoint(cfg.COLUMNAS_FUGA_TEMPORAL)

    # 2. Predicción individual con SHAP e inmunidad total ante variables post-registro inyectadas
    ficha_alto = {
        "nct_id": "NCT_NUEVO_1",
        "pais_principal": "United States",
        "study_type": "INTERVENTIONAL",
        "phase": "PHASE2",
        "allocation": "NON_RANDOMIZED",
        "patrocinador_principal_clase": "INDUSTRY",
        "has_dmc": "FALSE",
        "minimum_age": "20 Years",
        "maximum_age": "65 Years",
        "n_sitios": 1,
        "n_paises": 1,
        "criteria": "Inclusion Criteria:\n- Adult\nExclusion Criteria:\n" + "\n".join(f"- Crit {i}" for i in range(12)),
        "brief_title": "Refractory biomarker phase 2 trial",
        "brief_summary": "Strict eligibility single center oncology",
    }
    emb_alto = np.zeros(16, dtype=np.float32)
    emb_alto[0] = 2.0

    res_limpio = pred.predecir_uno(ficha_alto, embedding_bert=emb_alto, top_k_factores=4)
    res_con_fuga = pred.predecir_uno(
        {**ficha_alto, "enrollment": 50000, "why_stopped": "Terminated", "completion_date": "2028-01-01"},
        embedding_bert=emb_alto,
        top_k_factores=4,
    )
    assert res_limpio.probabilidad_terminacion == res_con_fuga.probabilidad_terminacion
    assert len(res_limpio.factores_principales) == 4
    assert all(f.direccion in ("aumenta_riesgo", "reduce_riesgo") for f in res_limpio.factores_principales)

    # 3. Importancia global SHAP y persistencia con joblib
    imp = pred.importancia_global_shap(df.iloc[:30].reset_index(drop=True), embeddings_bert=emb[:30])
    assert len(imp) == len(pred.feature_names_)
    assert imp["importancia_shap_media"].iloc[0] >= imp["importancia_shap_media"].iloc[-1]

    ruta_mod = pred.guardar(tmp_path / "predictor.joblib")
    recargado = prediccion.PredictorProtocolo.cargar(ruta_mod)
    res_recargado = recargado.predecir_uno(ficha_alto, embedding_bert=emb_alto, top_k_factores=4)
    assert res_recargado.probabilidad_terminacion == res_limpio.probabilidad_terminacion
