"""Pruebas unitarias de `augurium.modelos` y `augurium.texto`."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from augurium import evaluacion as ev
from augurium import modelos, texto

RNG = np.random.default_rng(42)


def _dataset_sintetico(n: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = (RNG.random(n) < 0.25).astype(np.int8)
    ids = [f"NCT{i:05d}" for i in range(n)]
    df = pd.DataFrame({
        "nct_id": ids,
        "terminado": y,
        "conjunto": ["entrenamiento"] * (n // 2) + ["prueba"] * (n - n // 2),
        "pais_principal": RNG.choice(["United States", "France", "Germany"], size=n),
        "phase": RNG.choice(["PHASE1", "PHASE2", "PHASE3", "NOT_APPLICABLE"], size=n),
        "has_dmc": RNG.choice(["TRUE", "FALSE", "MISSING"], size=n),
        "n_sitios": (y * 2 + RNG.integers(1, 10, size=n)).astype(float),
        "minimum_age": RNG.uniform(18, 50, size=n),
        "retraso_registro_dias": (30.0 - y.astype(float) * 15.0 + RNG.normal(0, 10, size=n)),
        "enrollment": RNG.integers(10, 500, size=n).astype(float),
        "enrollment_type": RNG.choice(["ACTUAL", "ESTIMATED"], size=n),
        "duracion_planeada_dias": (365.0 - y.astype(float) * 120.0 + RNG.normal(0, 40, size=n)),
        "texto_titulo_breve": [f"Trial {i}" for i in range(n)],
        "texto_resumen_breve": [f"Clinical study summary {i}" for i in range(n)],
    })
    # Embeddings sintéticos con señal parcial en las primeras 2 dimensiones
    emb_mat = RNG.normal(0, 1, size=(n, 16)).astype(np.float32)
    emb_mat[:, 0] += y * 1.5
    emb = pd.DataFrame(emb_mat, columns=[f"emb_{i:03d}" for i in range(16)])
    emb.insert(0, "nct_id", ids)
    return df, emb


def test_concatenar_textos_y_pca():
    df, emb = _dataset_sintetico(60)
    concat = texto.concatenar_textos(df)
    assert len(concat) == 60
    assert concat.iloc[0] == "Trial 0\nClinical study summary 0"

    proy = texto.ProyectorEmbeddingsPCA(n_componentes=8, semilla=0)
    X = emb.drop(columns=["nct_id"]).to_numpy()
    Z = proy.fit_transform(X[:40])
    Zt = proy.transform(X[40:])
    assert Z.shape == (40, 8) and Zt.shape == (20, 8)


def test_ensamble_submuestreo_y_peso():
    X = RNG.normal(size=(120, 4))
    y = np.array([1] * 20 + [0] * 100)
    X[:20, 0] += 2.0

    ens = modelos.EnsambleSubmuestreo(LogisticRegression(max_iter=500), n_modelos=5, semilla=0)
    ens.fit(X, y)
    probs = ens.predict_proba(X)
    assert len(ens.modelos_) == 5
    assert probs.shape == (120, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[:20, 1].mean() > probs[20:, 1].mean()
    assert modelos.peso_clase_positiva(y) == pytest.approx(5.0)


def test_columnas_tabulares_separa_m0_y_m1():
    df, _ = _dataset_sintetico(30)
    num_m0, cat_m0 = modelos.columnas_tabulares(df, conjunto="m0")
    num_m1, cat_m1 = modelos.columnas_tabulares(df, conjunto="m1")
    assert "retraso_registro_dias" not in num_m0
    assert "retraso_registro_dias" in num_m1
    assert "nct_id" not in num_m1 and "terminado" not in num_m1
    assert all(not c.startswith("texto_") for c in num_m1 + cat_m1)


def test_ninguna_variable_prohibida_en_ningun_modelo():
    from augurium import caracteristicas_m0 as cm0
    from augurium import config as cfg

    prohibidas = set(cfg.COLUMNAS_FUGA_TEMPORAL)
    df, _ = _dataset_sintetico(30)
    for conjunto in ("m0", "m1"):
        num, cat = modelos.columnas_tabulares(df, conjunto=conjunto)
        assert prohibidas.isdisjoint(num + cat)
    assert prohibidas.isdisjoint(cm0.COLUMNAS_NUMERICAS_M0)
    assert prohibidas.isdisjoint(cm0.COLUMNAS_CATEGORICAS_M0)
    assert prohibidas.isdisjoint(cm0.COLUMNAS_ADICIONALES_M1)


def test_evaluar_cv_repetida_rechaza_ids_distintos():
    df, _ = _dataset_sintetico(60)
    particiones = ev.asignar_particiones(df["nct_id"].iloc[:-1], df["terminado"].iloc[:-1], semillas=(0,), n_particiones=2)
    spec = modelos.EspecificacionModelo(nombre="M0_lr", estimador=LogisticRegression(), conjunto_variables="m0")
    with pytest.raises(ValueError, match="no coinciden"):
        modelos.evaluar_cv_repetida(df, particiones, [spec])


def test_evaluar_cv_repetida_y_comparar():
    df, emb = _dataset_sintetico(200)
    particiones = ev.asignar_particiones(df["nct_id"], df["terminado"], semillas=(0, 1), n_particiones=3)

    specs = [
        modelos.EspecificacionModelo(
            nombre="M0_lr",
            estimador=modelos.EnsambleSubmuestreo(LogisticRegression(max_iter=500), n_modelos=3, semilla=0),
            conjunto_variables="m0",
            usar_embeddings=False,
        ),
        modelos.EspecificacionModelo(
            nombre="M1_lr_emb",
            estimador=LogisticRegression(max_iter=500, class_weight="balanced"),
            conjunto_variables="m1",
            usar_embeddings=True,
            ajustar_umbral=True,
            n_componentes_pca=8,
        ),
    ]
    res = modelos.evaluar_cv_repetida(df, particiones, specs, embeddings=emb, min_frecuencia_cat=2)
    assert len(res) == 2 * 6  # 2 modelos x (2 reps * 3 folds)
    comp = ev.comparar_modelos(res, "M0_lr", "M1_lr_emb").set_index("metrica")
    assert comp.loc["auc_roc", "diferencia_media"] > 0


def test_evaluar_temporal_con_bootstrap():
    df, emb = _dataset_sintetico(200)
    specs = [
        modelos.EspecificacionModelo(
            nombre="M1_temp",
            estimador=LogisticRegression(max_iter=500, class_weight="balanced"),
            conjunto_variables="m1",
            usar_embeddings=True,
            ajustar_umbral=True,
            n_componentes_pca=6,
        )
    ]
    res = modelos.evaluar_temporal(df, specs, embeddings=emb, n_bootstrap=50, min_frecuencia_cat=2)
    assert set(res["metrica"]) == set(ev.METRICAS)
    assert (res["ic_inferior"] <= res["ic_superior"]).all()
