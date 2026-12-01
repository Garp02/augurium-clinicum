"""Pruebas unitarias del transformador de 640 variables de M0 (`augurium.caracteristicas_m0`)."""

import numpy as np
import pandas as pd
import pytest

from augurium import caracteristicas_m0 as cm0
from augurium import config as cfg


def _generar_cohorte_sintetica(n: int = 80, semilla: int = 42, vocab_amplio: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    paises = ["United States", "France", "Germany", "Canada", "United Kingdom", "Spain"]
    fases = ["PHASE1", "PHASE2", "PHASE3", "PHASE4", cfg.CATEGORIA_NO_APLICA, cfg.CATEGORIA_FALTANTE]
    clases = ["INDUSTRY", "NIH", "OTHER", "FED"]

    # Generamos suficiente vocabulario sintético para alcanzar el cupo exacto de 640 variables
    palabras_kw = []
    descripciones = []
    for i in range(n):
        if vocab_amplio:
            terminos = [f"biomarker_{ (i * 7 + k) % 450 }" for k in range(12)]
        else:
            terminos = [f"kw_{i % 5}", "oncology"]
        palabras_kw.append("; ".join(terminos))
        descripciones.append(
            f"Randomized clinical protocol {i} evaluating efficacy safety endpoint "
            f"pharmacokinetics cohort_{i % 10} dose_{i % 8} arm_{i % 4}."
        )

    enrollment = rng.integers(20, 500, size=n).astype(float)
    enrollment[0] = np.nan  # faltante numérico para verificar imputación

    return pd.DataFrame({
        "nct_id": [f"NCT{i:06d}" for i in range(n)],
        "terminado": rng.integers(0, 2, size=n).astype("int8"),
        "why_stopped": pd.Series(["Slow accrual" if i % 5 == 0 else pd.NA for i in range(n)], dtype="string"),
        "pais_principal": pd.Series(rng.choice(paises, size=n), dtype="string"),
        "study_type": pd.Series(rng.choice(["INTERVENTIONAL", "OBSERVATIONAL"], size=n), dtype="string"),
        "phase": pd.Series(rng.choice(fases, size=n), dtype="string"),
        "enrollment": pd.Series(enrollment, dtype="Float64"),
        "enrollment_type": pd.Series(rng.choice(["ACTUAL", "ANTICIPATED"], size=n), dtype="string"),
        "number_of_arms": pd.Series(rng.integers(1, 5, size=n), dtype="Int64"),
        "minimum_age": pd.Series(rng.choice([18.0, 21.0, np.nan], size=n), dtype="Float64"),
        "maximum_age": pd.Series(rng.choice([65.0, 80.0, np.nan], size=n), dtype="Float64"),
        "n_sitios": pd.Series(rng.integers(1, 30, size=n), dtype="Int64"),
        "n_paises": pd.Series(rng.integers(1, 5, size=n), dtype="Int64"),
        "n_colaboradores": pd.Series(rng.integers(0, 4, size=n), dtype="Int64"),
        "n_intervenciones": pd.Series(rng.integers(1, 4, size=n), dtype="Int64"),
        "n_desenlaces_primarios": pd.Series(rng.integers(1, 4, size=n), dtype="Int64"),
        "n_palabras_clave": pd.Series(rng.integers(1, 10, size=n), dtype="Int64"),
        "allocation": pd.Series(rng.choice(["RANDOMIZED", "NON_RANDOMIZED", cfg.CATEGORIA_NO_APLICA], size=n), dtype="string"),
        "masking": pd.Series(rng.choice(["NONE", "DOUBLE", "QUAD"], size=n), dtype="string"),
        "patrocinador_principal_clase": pd.Series(rng.choice(clases, size=n), dtype="string"),
        "has_dmc": pd.Series(rng.choice(["TRUE", "FALSE", cfg.CATEGORIA_FALTANTE], size=n), dtype="string"),
        "healthy_volunteers": pd.Series(rng.choice(["TRUE", "FALSE"], size=n), dtype="string"),
        "tiene_placebo": pd.Series(rng.choice(["TRUE", "FALSE"], size=n), dtype="string"),
        "texto_palabras_clave": pd.Series(palabras_kw, dtype="string"),
        "texto_resumen_breve": pd.Series([f"Brief summary of study {i} clinical outcome" for i in range(n)], dtype="string"),
        "texto_descripcion_detallada": pd.Series(descripciones, dtype="string"),
        "texto_criterios": pd.Series([f"Inclusion age adult criteria_{i % 6} exclusion pregnancy" for i in range(n)], dtype="string"),
        # Variable derivada de M1 que NO debe entrar en M0
        "retraso_registro_dias": pd.Series(rng.normal(0, 10, size=n), dtype="Float64"),
    })


def test_dimension_exacta_640_y_exclusion_columnas_m1():
    df = _generar_cohorte_sintetica(n=90, vocab_amplio=True)
    prep = cm0.PreprocesadorM0(dim_total_objetivo=640, dim_doc2vec=200, epocas_doc2vec=3, semilla=0)
    X_mat = prep.fit_transform(df)

    assert X_mat.shape == (90, 640)
    assert X_mat.dtype == np.float32
    assert not np.isnan(X_mat).any()

    nombres = prep.get_feature_names_out()
    assert len(nombres) == 640
    assert "num__retraso_registro_dias" not in nombres
    assert "num__terminado" not in nombres


def test_aislamiento_entre_entrenamiento_y_prueba_e_invariancia_orden():
    df = _generar_cohorte_sintetica(n=60, vocab_amplio=False)
    ent = df.iloc[:45].copy()
    pru = df.iloc[45:].copy()

    # Inyectamos categoría inédita, término exclusivo de prueba y faltante en prueba
    pru.iloc[0, pru.columns.get_loc("phase")] = "FASE_INEDITA_PRUEBA"
    pru.iloc[0, pru.columns.get_loc("texto_palabras_clave")] = "terminoexclusivoprueba999"
    pru.iloc[0, pru.columns.get_loc("enrollment")] = pd.NA

    prep = cm0.PreprocesadorM0(dim_total_objetivo=None, dim_doc2vec=32, max_tfidf=20, epocas_doc2vec=3, semilla=7)
    X_ent = prep.fit_transform(ent)
    X_pru = prep.transform(pru)

    assert X_ent.shape[1] == X_pru.shape[1]
    assert not np.isnan(X_pru).any()
    nombres = set(prep.get_feature_names_out())
    assert "tfidf__terminoexclusivoprueba999" not in nombres
    assert "cat__phase_FASE_INEDITA_PRUEBA" not in nombres

    # Invariancia exacta al evaluar un solo renglón frente al lote completo (clave para prediccion.py)
    fila_sola = prep.transform(pru.iloc[[3]])
    np.testing.assert_allclose(fila_sola[0], X_pru[3], rtol=1e-6, atol=1e-6)


def test_modo_libre_de_fuga_y_sin_imputacion_para_xgboost():
    df = _generar_cohorte_sintetica(n=40, vocab_amplio=False)
    prep = cm0.PreprocesadorM0(
        dim_total_objetivo=None,
        dim_doc2vec=16,
        max_tfidf=15,
        libre_de_fuga=True,
        imputar_numericas=False,
        escalar_numericas=False,
        epocas_doc2vec=2,
    )
    X = prep.fit_transform(df)
    nombres = set(prep.get_feature_names_out())

    # Ninguna columna de COLUMNAS_FUGA_TEMPORAL (enrollment, enrollment_type, etc.) puede aparecer
    for col_fuga in cfg.COLUMNAS_FUGA_TEMPORAL:
        assert f"num__{col_fuga}" not in nombres
        assert not any(n.startswith(f"cat__{col_fuga}_") for n in nombres)

    # Con imputar_numericas=False se preservan NaN en minimum_age/maximum_age para XGBoost nativo
    assert np.isnan(X).any()
