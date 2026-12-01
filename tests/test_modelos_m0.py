"""Pruebas unitarias de los ensambles, búsqueda y evaluación de M0 (`augurium.modelos_m0`)."""

import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from augurium import caracteristicas_m0 as cm0
from augurium import evaluacion as ev
from augurium import modelos_m0 as mm0


def _datos_matriz_informativa(n: int = 240, d: int = 20, semilla: int = 11) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(semilla)
    X = rng.normal(0, 1, size=(n, d)).astype(np.float32)
    # Prevalencia minoritaria (~15 %) con señal real en las primeras 4 columnas
    logit = -1.9 + 1.3 * X[:, 0] - 1.1 * X[:, 1] + 0.9 * X[:, 2] + 0.7 * X[:, 3]
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < prob).astype(int)
    if y.sum() < 15:
        y[:15] = 1
    return X, y


def _cohorte_sintetica_con_senal(n: int = 120, semilla: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    y = np.zeros(n, dtype="int8")
    y[:24] = 1
    rng.shuffle(y)

    fases = np.where(y == 1, rng.choice(["PHASE2", "PHASE3"], size=n, p=[0.75, 0.25]),
                     rng.choice(["PHASE1", "PHASE3", "PHASE4"], size=n))
    enrollment = np.where(y == 1, rng.integers(10, 45, size=n), rng.integers(60, 300, size=n))
    kw = [" oncology; biomarker_risk " if yi == 1 else " healthy; standard_care " for yi in y]
    desc = [
        "Multicenter trial complex protocol strict criteria refractory population."
        if yi == 1 else
        "Standard observational follow up routine clinical visit completed."
        for yi in y
    ]

    return pd.DataFrame({
        "nct_id": [f"NCT{i:06d}" for i in range(n)],
        "terminado": pd.Series(y, dtype="int8"),
        "conjunto": ["entrenamiento" if i < 80 else "prueba" for i in range(n)],
        "pais_principal": pd.Series(rng.choice(["United States", "France", "Germany"], size=n), dtype="string"),
        "study_type": pd.Series(rng.choice(["INTERVENTIONAL", "OBSERVATIONAL"], size=n), dtype="string"),
        "phase": pd.Series(fases, dtype="string"),
        "enrollment": pd.Series(enrollment, dtype="Int64"),
        "enrollment_type": pd.Series(["ACTUAL"] * n, dtype="string"),
        "n_sitios": pd.Series(np.where(y == 1, rng.integers(1, 3, size=n), rng.integers(3, 15, size=n)), dtype="Int64"),
        "n_paises": pd.Series(rng.integers(1, 4, size=n), dtype="Int64"),
        "patrocinador_principal_clase": pd.Series(rng.choice(["INDUSTRY", "OTHER", "NIH"], size=n), dtype="string"),
        "allocation": pd.Series(rng.choice(["RANDOMIZED", "NON_RANDOMIZED"], size=n), dtype="string"),
        "has_dmc": pd.Series(rng.choice(["TRUE", "FALSE"], size=n), dtype="string"),
        "texto_palabras_clave": pd.Series(kw, dtype="string"),
        "texto_resumen_breve": pd.Series(desc, dtype="string"),
        "texto_descripcion_detallada": pd.Series(desc, dtype="string"),
    }).sort_values("nct_id").reset_index(drop=True)


def test_arquitectura_estimadores_por_defecto():
    mlp = mm0.construir_estimador_base("mlp")
    rf = mm0.construir_estimador_base("rf")
    assert mlp.hidden_layer_sizes == (100,)
    assert rf.n_estimators == 1000


@pytest.mark.parametrize("algoritmo", mm0.ALGORITMOS_M0)
def test_ensamble_submuestreo_1a1_todos_los_algoritmos(algoritmo):
    X, y = _datos_matriz_informativa()
    n_pos = int(y.sum())
    ens = mm0.EnsambleSubmuestreoM0(
        algoritmo=algoritmo,
        n_modelos=4,
        n_arboles_rf=40,  # ligero para prueba rápida; el valor por defecto se verifica arriba
        semilla=0,
    )
    ens.fit(X, y)

    assert len(ens.modelos_) == 4
    # Cada submuestra 1:1 tiene exactamente 2 * n_positivos observaciones
    assert ens.tamanios_submuestra_ == [2 * n_pos] * 4

    proba = ens.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert roc_auc_score(y, ens.puntaje(X)) > 0.75

    pred = ens.predict(X)
    assert set(np.unique(pred)).issubset({0, 1})


def test_busqueda_hiperparametros_y_evaluacion_particiones_y_temporal(tmp_path):
    df = _cohorte_sintetica_con_senal(n=120)
    fab_ligero = lambda s: cm0.PreprocesadorM0(
        dim_total_objetivo=None, dim_doc2vec=12, max_tfidf=15, epocas_doc2vec=2, semilla=s
    )

    ruta_hip = tmp_path / "hip_m0.json"
    hip = mm0.buscar_hiperparametros_m0(
        df.iloc[:90],
        df["terminado"].iloc[:90],
        algoritmos=("logistica", "xgboost"),
        n_config=2,
        n_particiones_cv=3,
        n_modelos_ensamble=2,
        semilla=0,
        fabricante_preprocesador=fab_ligero,
        ruta_guardar=ruta_hip,
    )
    assert ruta_hip.exists()
    cargado = json.loads(ruta_hip.read_text())
    assert set(cargado.keys()) == {"logistica", "xgboost"}
    assert cargado["logistica"]["n_config_evaluadas"] == 2

    particiones = ev.asignar_particiones(df["nct_id"], df["terminado"], semillas=(0,), n_particiones=3)
    res_cv, pred_cv, _ = mm0.evaluar_m0_particiones(
        df,
        particiones,
        algoritmos=("logistica", "xgboost"),
        hiperparametros=hip,
        incluir_alias_a0=True,
        n_modelos_ensamble=2,
        fabricante_preprocesador=fab_ligero,
    )
    assert set(res_cv["modelo"].unique()) == {"M0_LR", "M0_XGB", "A0"}
    assert len(res_cv[res_cv["modelo"] == "M0_XGB"]) == 3
    assert len(pred_cv[pred_cv["modelo"] == "M0_XGB"]) == len(df)
    assert ev.resumir(res_cv).shape == (3, 10)

    # Evaluación temporal (Análisis 3) libre de fuga con intervalos bootstrap
    fab_sin_fuga = lambda s: cm0.PreprocesadorM0(
        dim_total_objetivo=None, dim_doc2vec=12, max_tfidf=15,
        libre_de_fuga=True, epocas_doc2vec=2, semilla=s,
    )
    res_tem, pred_tem, _ = mm0.evaluar_m0_temporal(
        df,
        algoritmos=("logistica", "xgboost"),
        hiperparametros=hip,
        n_modelos_ensamble=2,
        n_bootstrap=40,
        fabricante_preprocesador=fab_sin_fuga,
    )
    assert set(res_tem["modelo"]) == {"M0_LR", "M0_XGB"}
    for _, fila in res_tem.iterrows():
        assert fila["auc_roc_ic_inf"] <= fila["auc_roc"] <= fila["auc_roc_ic_sup"]
        assert "lift_20" in fila and "lift_20_ic_inf" in fila
    assert len(pred_tem) == 2 * int((df["conjunto"] == "prueba").sum())
