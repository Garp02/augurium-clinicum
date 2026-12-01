"""Verificación del diseño de la prueba con datos simulados (día 3 del cronograma)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from augurium import evaluacion as ev

RNG = np.random.default_rng(123)


def _datos(n=5000, prevalencia=0.115):
    y = (RNG.random(n) < prevalencia).astype(int)
    ids = pd.Series([f"NCT{i:08d}" for i in range(n)])
    return ids, y


def test_particiones_25_estratificadas_y_reproducibles():
    ids, y = _datos()
    t1 = ev.asignar_particiones(ids, y)
    t2 = ev.asignar_particiones(ids, y)
    pd.testing.assert_frame_equal(t1, t2)
    pares = list(ev.iterar_particiones(t1))
    assert len(pares) == 25
    for _, _, ent, pru in pares:
        assert len(set(ent) & set(pru)) == 0 and len(ent) + len(pru) == len(y)
        assert abs(len(pru) / len(y) - 0.20) < 0.01
        assert abs(y[pru].mean() - y.mean()) < 0.01
    # cada estudio aparece exactamente una vez como prueba en cada repetición
    for rep in range(5):
        vistos = np.concatenate([p for r, _, _, p in pares if r == rep])
        assert sorted(vistos) == list(range(len(y)))
    # repeticiones distintas generan particiones distintas
    assert not (t1["rep_0"] == t1["rep_1"]).all()


def test_lift_casos_limite():
    y = np.array([1] * 10 + [0] * 90)
    perfecto = np.r_[np.ones(10), np.zeros(90)]
    assert ev.lift_superior(y, perfecto) == pytest.approx(5.0)  # 10/20 entre 10/100
    azar = np.array([ev.lift_superior(y, RNG.random(100)) for _ in range(2000)])
    assert azar.mean() == pytest.approx(1.0, abs=0.05)


def test_metricas_modelo_informativo():
    _, y = _datos()
    puntaje = y * 0.8 + RNG.normal(0, 0.6, len(y))
    m = ev.calcular_metricas(y, puntaje, umbral=ev.umbral_max_f1(y, puntaje))
    assert 0.75 < m["auc_roc"] < 0.95
    assert m["auc_pr"] > y.mean()  # mejor que la línea base
    assert m["lift_20"] > 2
    assert set(m) == set(ev.METRICAS)


def test_prueba_t_corregida_es_mas_conservadora():
    d = RNG.normal(0.01, 0.01, 25)
    r = ev.prueba_t_corregida(d)
    ee_ingenuo = d.std(ddof=1) / np.sqrt(25)
    ee_corregido = (r.ic_superior - r.diferencia_media) / 2.0639  # t_{0.975, 24}
    assert ee_corregido / ee_ingenuo == pytest.approx(np.sqrt(1 + 25 * 0.25), rel=1e-3)
    assert r.n == 25


def test_prueba_t_sin_diferencia_no_supera():
    d = RNG.normal(0, 0.01, 25)
    r = ev.prueba_t_corregida(d - d.mean())  # diferencia media exactamente cero
    assert not r.supera and r.ic_inferior < 0 < r.ic_superior and r.p_valor > 0.99


def test_comparar_modelos_pareado():
    ids, y = _datos(3000)
    tabla = ev.asignar_particiones(ids, y)
    senal = y + RNG.normal(0, 1.0, len(y))
    filas = []
    for rep, k, _, pru in ev.iterar_particiones(tabla):
        debil = senal[pru] + RNG.normal(0, 2.0, len(pru))
        fuerte = senal[pru]
        filas.append({"modelo": "M0", "repeticion": rep, "particion": k, **ev.calcular_metricas(y[pru], debil)})
        filas.append({"modelo": "M1", "repeticion": rep, "particion": k, **ev.calcular_metricas(y[pru], fuerte)})
    res = pd.DataFrame(filas)
    comp = ev.comparar_modelos(res, "M0", "M1").set_index("metrica")
    assert comp.loc["auc_roc", "supera"]
    assert ev.resumir(res).shape == (2, 10)
    with pytest.raises(ValueError):
        ev.comparar_modelos(res.iloc[:-1], "M0", "M1")


def test_intervalo_bootstrap_contiene_estimacion():
    _, y = _datos(2000)
    puntaje = y + RNG.normal(0, 1, len(y))
    est, lo, hi = ev.intervalo_bootstrap(y, puntaje, roc_auc_score, n=200)
    assert lo < est < hi and hi - lo < 0.1


def test_generar_reporte_comparativo_y_referencia(tmp_path):
    ids, y = _datos(1500)
    tabla = ev.asignar_particiones(ids, y)
    senal = y + RNG.normal(0, 0.8, len(y))
    filas = []
    for rep, k, _, pru in ev.iterar_particiones(tabla):
        p_m0 = 1 / (1 + np.exp(-(senal[pru] + RNG.normal(0, 1.4, len(pru)) - 0.5)))
        p_a1 = 1 / (1 + np.exp(-(senal[pru] + RNG.normal(0, 0.8, len(pru)) - 0.5)))
        p_m1 = 1 / (1 + np.exp(-(senal[pru] - 0.5)))
        filas.append({"modelo": "M0_XGB", "repeticion": rep, "particion": k, **ev.calcular_metricas(y[pru], p_m0)})
        filas.append({"modelo": "A0", "repeticion": rep, "particion": k, **ev.calcular_metricas(y[pru], p_m0)})
        filas.append({"modelo": "A1", "repeticion": rep, "particion": k, **ev.calcular_metricas(y[pru], p_a1)})
        filas.append({"modelo": "M1", "repeticion": rep, "particion": k, **ev.calcular_metricas(y[pru], p_m1)})

    res = pd.DataFrame(filas)
    salidas = ev.generar_reporte_comparativo(res, dir_salida=tmp_path, prefijo="prueba")
    assert set(salidas.keys()) == {"resumen", "contraste_referencia", "comparacion_m0_vs_m1", "ablacion"}
    assert (tmp_path / "resumen_prueba.csv").exists()
    assert (tmp_path / "comparacion_m0_vs_m1_prueba.csv").exists()
    assert (tmp_path / "contraste_referencia_prueba.csv").exists()
    comp_m1 = salidas["comparacion_m0_vs_m1"].set_index("metrica")
    assert bool(comp_m1.loc["auc_roc", "supera"]) is True


def test_diferencia_bootstrap_pareada_detecta_mejora_y_no_inventa():
    n = 4000
    y = (RNG.random(n) < 0.12).astype(int)
    debil = y * 0.3 + RNG.random(n)
    fuerte = y * 1.5 + RNG.random(n)
    auc = lambda yt, ps: roc_auc_score(yt, ps)
    r = ev.diferencia_bootstrap_pareada(y, debil, fuerte, auc, n=200, semilla=0)
    assert r["diferencia"] > 0 and r["ic_inferior"] > 0 and r["p_bilateral"] <= 0.01
    r0 = ev.diferencia_bootstrap_pareada(y, debil, debil, auc, n=200, semilla=0)
    assert r0["diferencia"] == 0 and r0["ic_inferior"] == 0 and r0["ic_superior"] == 0


def test_correccion_holm_conserva_orden_y_es_monotona():
    p = np.array([0.04, 0.001, 0.03, 0.5])
    aj = ev.correccion_holm(p)
    np.testing.assert_allclose(aj, [0.09, 0.004, 0.09, 0.5])
    assert np.all(aj >= p)
