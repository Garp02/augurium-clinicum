"""Pruebas unitarias de `augurium.interpretabilidad` (TreeSHAP nativo de XGBoost)."""

import numpy as np
import pytest
from xgboost import XGBClassifier

from augurium import interpretabilidad as interp

RNG = np.random.default_rng(7)


def test_shap_global_bloques_local_y_graficas(tmp_path):
    n = 180
    X = RNG.normal(size=(n, 6))
    y = ((X[:, 0] * 1.8 - X[:, 4] * 1.4 + RNG.normal(0, 0.5, size=n)) > 0).astype(int)
    nombres = ["n_sitios", "phase_PHASE2", "minimum_age", "pubmedbert_pca_000", "pubmedbert_pca_001", "pubmedbert_pca_002"]

    modelo = XGBClassifier(n_estimators=40, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=0)
    modelo.fit(X, y)

    shap_vals, base = interp.calcular_shap_xgboost(modelo, X, nombres)
    assert shap_vals.shape == (n, 6)
    assert base.shape == (n,)

    # Propiedad de aditividad de SHAP: base + sum(shap) == margen bruto
    margen = modelo.predict(X, output_margin=True)
    assert np.allclose(base + shap_vals.sum(axis=1), margen, atol=1e-4)

    res = interp.resumen_importancia_global(shap_vals, nombres)
    assert res.iloc[0]["variable"] in {"n_sitios", "pubmedbert_pca_001"}
    assert res["peso_relativo"].sum() == pytest.approx(1.0)

    bloques = interp.resumen_por_bloque(shap_vals, nombres)
    assert set(bloques["bloque"]) == {"estructurada", "pubmedbert"}
    assert bloques["peso_relativo"].sum() == pytest.approx(1.0)

    loc = interp.explicacion_local(shap_vals, base, nombres, indice=0, top_k=3)
    assert len(loc) == 3 and set(loc["direccion"]).issubset({"aumenta_riesgo", "reduce_riesgo"})

    f1 = interp.graficar_importancia_global(res, tmp_path / "global.png", top_n=5)
    f2 = interp.graficar_bloques(bloques, tmp_path / "bloques.png")
    assert f1.exists() and f1.stat().st_size > 0
    assert f2.exists() and f2.stat().st_size > 0
