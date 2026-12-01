"""Ejecución reproducible de Análisis 1 (ablación A0-A3/M1), Análisis 3 (temporal + bootstrap) y TreeSHAP.

Guarda todas las salidas oficiales en `reportes/`:
  - `reportes/hiperparametros_m1.json`
  - `reportes/resultados_analisis1.csv` y `reportes/comparacion_analisis1.csv`
  - `reportes/resultados_analisis3.csv`, `reportes/predicciones_analisis3.parquet`, `reportes/bootstrap_analisis3.csv`
  - `reportes/shap_importancia_global.csv`, `reportes/shap_bloques.csv` y `reportes/figuras/shap_*.png`

Uso:
    python -m augurium.experimentos --todo
    python -m augurium.experimentos --analisis 3 --shap
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from xgboost import XGBClassifier

from augurium import config as cfg
from augurium import etiquetas
from augurium import evaluacion as ev
from augurium import interpretabilidad as interp
from augurium import modelos
from augurium.texto import ProyectorEmbeddingsPCA, ruta_embeddings

ESPACIO_XGB_M1 = {
    "n_estimators": [200, 350, 500],
    "max_depth": [4, 5, 6, 8],
    "learning_rate": [0.02, 0.05, 0.08, 0.12],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [0.5, 1.0, 3.0, 5.0],
}


def _xgb_base(params: dict | None = None, semilla: int = cfg.SEMILLA_GLOBAL) -> XGBClassifier:
    p = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=semilla,
    )
    if params:
        p.update(params)
    return XGBClassifier(**p)


def afinar_xgb_en_fold0(
    df: pd.DataFrame,
    particiones: pd.DataFrame,
    embeddings: pd.DataFrame,
    objetivo: str = "terminado",
) -> dict:
    """Búsqueda aleatoria de 20 configs (CV-3) en (rep=0, fold=0) para fijar hiperparámetros de M1."""
    df_ord = df.set_index("nct_id").loc[particiones["nct_id"]].reset_index()
    y = df_ord[objetivo].to_numpy(dtype=int)
    cols_emb = [c for c in embeddings.columns if c != "nct_id"]
    emb_mat = embeddings.set_index("nct_id").loc[particiones["nct_id"], cols_emb].to_numpy(dtype=np.float32)

    _, _, idx_ent, idx_pru = next(ev.iterar_particiones(particiones))
    spec_tmp = modelos.EspecificacionModelo(
        nombre="A3_M1", estimador=_xgb_base(), conjunto_variables="m1", escalar=False, usar_embeddings=True
    )
    X_ent, _ = modelos._preparar_fold(
        df_ord.iloc[idx_ent], df_ord.iloc[idx_pru], spec_tmp, emb_mat[idx_ent], emb_mat[idx_pru]
    )
    y_ent = y[idx_ent]
    base = _xgb_base()
    base.set_params(scale_pos_weight=modelos.peso_clase_positiva(y_ent))
    _, mejores = modelos.buscar_hiperparametros(
        base, ESPACIO_XGB_M1, X_ent, y_ent,
        n_iter=cfg.N_CONFIG_BUSQUEDA, cv=cfg.N_PARTICIONES_BUSQUEDA, semilla=cfg.SEMILLA_GLOBAL,
    )
    cfg.REPORTES.mkdir(parents=True, exist_ok=True)
    (cfg.REPORTES / "hiperparametros_m1.json").write_text(json.dumps(mejores, indent=2))
    print("Mejores hiperparámetros M1 (rep 0, fold 0):", mejores, flush=True)
    return mejores


def _especificaciones_ablacion(params_xgb: dict) -> list[modelos.EspecificacionModelo]:
    return [
        modelos.EspecificacionModelo(
            nombre="A0",
            estimador=modelos.EnsambleSubmuestreo(_xgb_base(params_xgb), n_modelos=10, semilla=cfg.SEMILLA_GLOBAL),
            conjunto_variables="m0",
            escalar=False,
            usar_embeddings=False,
            ajustar_umbral=False,
            sensible_al_costo=False,
        ),
        modelos.EspecificacionModelo(
            nombre="A1",
            estimador=_xgb_base(params_xgb),
            conjunto_variables="m0",
            escalar=False,
            usar_embeddings=False,
            ajustar_umbral=False,
            sensible_al_costo=True,
        ),
        modelos.EspecificacionModelo(
            nombre="A2",
            estimador=_xgb_base(params_xgb),
            conjunto_variables="m1",
            escalar=False,
            usar_embeddings=False,
            ajustar_umbral=False,
            sensible_al_costo=True,
        ),
        modelos.EspecificacionModelo(
            nombre="A3_M1",
            estimador=_xgb_base(params_xgb),
            conjunto_variables="m1",
            escalar=False,
            usar_embeddings=True,
            ajustar_umbral=True,
            n_componentes_pca=100,
            sensible_al_costo=True,
        ),
    ]


def correr_analisis1(params_xgb: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta la escalera de ablación A0 -> A1 -> A2 -> A3 (M1) sobre las 25 particiones."""
    df = pd.read_parquet(cfg.ORO / "tabla_replicacion.parquet")
    emb = pd.read_parquet(ruta_embeddings("tabla_replicacion"))
    particiones = pd.read_parquet(cfg.REPORTES / "particiones_replicacion.parquet")

    if params_xgb is None:
        ruta_hp = cfg.REPORTES / "hiperparametros_m1.json"
        params_xgb = json.loads(ruta_hp.read_text()) if ruta_hp.exists() else afinar_xgb_en_fold0(df, particiones, emb)

    specs = _especificaciones_ablacion(params_xgb)
    print(f"Corriendo Análisis 1 ({len(specs)} modelos x 25 particiones)...", flush=True)
    res = modelos.evaluar_cv_repetida(df, particiones, specs, objetivo="terminado", embeddings=emb)
    res.to_csv(cfg.REPORTES / "resultados_analisis1.csv", index=False)

    comps = []
    for base in ("A0", "A1", "A2"):
        c = ev.comparar_modelos(res, base, "A3_M1")
        c.insert(0, "referencia", base)
        c.insert(1, "propuesto", "A3_M1")
        comps.append(c)
    comp_df = pd.concat(comps, ignore_index=True)
    comp_df.to_csv(cfg.REPORTES / "comparacion_analisis1.csv", index=False)

    print("Resumen Análisis 1 (media en 25 particiones):")
    print(ev.resumir(res).round(4), flush=True)
    return res, comp_df


def correr_analisis2(params_xgb: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta Análisis 2 (terminación por bajo reclutamiento) en las 25 particiones de A2."""
    df_rep = pd.read_parquet(cfg.ORO / "tabla_replicacion.parquet")
    df_a2 = etiquetas.etiqueta_analisis2(df_rep).sort_values("nct_id").reset_index(drop=True)
    emb = pd.read_parquet(ruta_embeddings("tabla_replicacion"))
    emb = emb[emb["nct_id"].isin(set(df_a2["nct_id"]))].reset_index(drop=True)
    particiones = pd.read_parquet(cfg.REPORTES / "particiones_analisis2.parquet")

    if params_xgb is None:
        ruta_hp = cfg.REPORTES / "hiperparametros_m1.json"
        params_xgb = json.loads(ruta_hp.read_text()) if ruta_hp.exists() else {}

    specs = _especificaciones_ablacion(params_xgb)
    print(f"Corriendo Análisis 2 ({len(specs)} modelos x 25 particiones, n={len(df_a2):,})...", flush=True)
    res = modelos.evaluar_cv_repetida(df_a2, particiones, specs, objetivo="bajo_reclutamiento", embeddings=emb)
    res.to_csv(cfg.REPORTES / "resultados_analisis2.csv", index=False)

    comps = []
    for base in ("A0", "A1", "A2"):
        c = ev.comparar_modelos(res, base, "A3_M1")
        c.insert(0, "referencia", base)
        c.insert(1, "propuesto", "A3_M1")
        comps.append(c)
    comp_df = pd.concat(comps, ignore_index=True)
    comp_df.to_csv(cfg.REPORTES / "comparacion_analisis2.csv", index=False)

    print("Resumen Análisis 2 (media en 25 particiones):")
    print(ev.resumir(res).round(4), flush=True)
    return res, comp_df


def correr_analisis3_y_shap(params_xgb: dict | None = None, correr_shap: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta Análisis 3 temporal libre de fuga, bootstrap 1000x y TreeSHAP sobre M1."""
    df = pd.read_parquet(cfg.ORO / "tabla_temporal.parquet")
    emb = pd.read_parquet(ruta_embeddings("tabla_temporal"))

    if params_xgb is None:
        ruta_hp = cfg.REPORTES / "hiperparametros_m1.json"
        params_xgb = json.loads(ruta_hp.read_text()) if ruta_hp.exists() else {}

    df_ent = df[df["conjunto"] == "entrenamiento"].reset_index(drop=True)
    df_pru = df[df["conjunto"] == "prueba"].reset_index(drop=True)
    y_ent = df_ent["terminado"].to_numpy(dtype=int)
    y_pru = df_pru["terminado"].to_numpy(dtype=int)

    cols_emb = [c for c in emb.columns if c != "nct_id"]
    emb_idx = emb.set_index("nct_id")
    e_ent = emb_idx.loc[df_ent["nct_id"], cols_emb].to_numpy(dtype=np.float32)
    e_pru = emb_idx.loc[df_pru["nct_id"], cols_emb].to_numpy(dtype=np.float32)

    specs = [s for s in _especificaciones_ablacion(params_xgb) if s.nombre in ("A0", "A2", "A3_M1")]
    filas_res = []
    filas_boot = []
    preds = pd.DataFrame({"nct_id": df_pru["nct_id"], "terminado": y_pru})

    modelo_m1_final = None
    X_pru_m1 = None
    nombres_m1: list[str] = []

    for spec in specs:
        num, cat = modelos.columnas_tabulares(df_ent, conjunto=spec.conjunto_variables)
        prep = modelos.construir_preprocesador(num, cat, escalar=spec.escalar)
        X_ent = prep.fit_transform(df_ent)
        X_pru = prep.transform(df_pru)
        nombres = list(prep.get_feature_names_out())

        if spec.usar_embeddings:
            pca = ProyectorEmbeddingsPCA(n_componentes=spec.n_componentes_pca, semilla=cfg.SEMILLA_GLOBAL)
            E_ent = pca.fit_transform(e_ent)
            E_pru = pca.transform(e_pru)
            X_ent = sparse.hstack([X_ent, sparse.csr_matrix(E_ent)], format="csr")
            X_pru = sparse.hstack([X_pru, sparse.csr_matrix(E_pru)], format="csr")
            nombres += [f"pubmedbert_pca_{i:03d}" for i in range(E_ent.shape[1])]

        m = _xgb_base(params_xgb) if spec.nombre != "A0" else modelos.EnsambleSubmuestreo(_xgb_base(params_xgb), n_modelos=10, semilla=cfg.SEMILLA_GLOBAL)
        if spec.sensible_al_costo and "scale_pos_weight" in m.get_params():
            m.set_params(scale_pos_weight=modelos.peso_clase_positiva(y_ent))
        umbral = modelos.ajustar_umbral_interno(m, X_ent, y_ent, semilla=cfg.SEMILLA_GLOBAL) if spec.ajustar_umbral else 0.5
        m.fit(X_ent, y_ent)
        puntaje = m.predict_proba(X_pru)[:, 1]
        preds[f"puntaje_{spec.nombre}"] = puntaje

        met = ev.calcular_metricas(y_pru, puntaje, umbral=umbral)
        filas_res.append({"modelo": spec.nombre, "umbral": round(umbral, 4), **met})

        for metrica in ev.METRICAS:
            fn = lambda yt, ps, m_name=metrica, u=umbral: ev.calcular_metricas(yt, ps, umbral=u)[m_name]
            est, lo, hi = ev.intervalo_bootstrap(y_pru, puntaje, fn, n=cfg.N_BOOTSTRAP, semilla=cfg.SEMILLA_GLOBAL)
            filas_boot.append({
                "modelo": spec.nombre,
                "metrica": metrica,
                "estimacion": round(est, 4),
                "ic_inferior": round(lo, 4),
                "ic_superior": round(hi, 4),
                "umbral": round(umbral, 4),
                "cumple_exito_negocio": bool(metrica == "lift_20" and est >= cfg.LIFT_EXITO_NEGOCIO),
            })

        if spec.nombre == "A3_M1":
            modelo_m1_final = m
            X_pru_m1 = X_pru
            nombres_m1 = nombres

    res_df = pd.DataFrame(filas_res)
    boot_df = pd.DataFrame(filas_boot)
    cfg.REPORTES.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(cfg.REPORTES / "resultados_analisis3.csv", index=False)
    boot_df.to_csv(cfg.REPORTES / "bootstrap_analisis3.csv", index=False)
    preds.to_parquet(cfg.REPORTES / "predicciones_analisis3.parquet", index=False)

    print("Resumen Análisis 3 (prueba temporal 2013-2017, libre de fuga):")
    print(res_df.round(4), flush=True)

    if correr_shap and modelo_m1_final is not None and X_pru_m1 is not None:
        print("Calculando TreeSHAP nativo sobre M1 (Análisis 3)...", flush=True)
        n_shap = min(5000, X_pru_m1.shape[0])
        rng = np.random.default_rng(cfg.SEMILLA_GLOBAL)
        idx_s = np.sort(rng.choice(X_pru_m1.shape[0], size=n_shap, replace=False))
        shap_vals, _ = interp.calcular_shap_xgboost(modelo_m1_final, X_pru_m1[idx_s], nombres_m1)
        imp_global = interp.resumen_importancia_global(shap_vals, nombres_m1)
        imp_bloques = interp.resumen_por_bloque(shap_vals, nombres_m1)
        imp_global.to_csv(cfg.REPORTES / "shap_importancia_global.csv", index=False)
        imp_bloques.to_csv(cfg.REPORTES / "shap_bloques.csv", index=False)
        fig_dir = cfg.REPORTES / "figuras"
        interp.graficar_importancia_global(imp_global, fig_dir / "shap_importancia_global_m1.png")
        interp.graficar_bloques(imp_bloques, fig_dir / "shap_bloques_m1.png")
        print("Contribución por bloque (TreeSHAP):")
        print(imp_bloques, flush=True)

    return res_df, boot_df


def comparar_analisis3_pareado(referencia: str = "A0", propuesto: str = "A3_M1") -> pd.DataFrame:
    """Diferencia pareada M1 - A0 en la prueba temporal con bootstrap estratificado (1000x).

    Lee las predicciones ya guardadas y el umbral de cada modelo en `resultados_analisis3.csv`,
    así que no reentrena nada. Guarda `reportes/comparacion_analisis3.csv`.
    """
    preds = pd.read_parquet(cfg.REPORTES / "predicciones_analisis3.parquet")
    umbrales = pd.read_csv(cfg.REPORTES / "resultados_analisis3.csv").set_index("modelo")["umbral"]
    y = preds["terminado"].to_numpy(dtype=int)
    filas = []
    for metrica in ev.METRICAS:
        def _f(u: float, m: str = metrica):
            return lambda yt, ps: ev.calcular_metricas(yt, ps, umbral=u)[m]
        r = ev.diferencia_bootstrap_pareada(
            y,
            preds[f"puntaje_{referencia}"].to_numpy(),
            preds[f"puntaje_{propuesto}"].to_numpy(),
            funcion_a=_f(float(umbrales[referencia])),
            funcion_b=_f(float(umbrales[propuesto])),
            n=cfg.N_BOOTSTRAP,
            semilla=cfg.SEMILLA_GLOBAL,
        )
        filas.append({"referencia": referencia, "propuesto": propuesto, "metrica": metrica,
                      **{k: round(v, 6) for k, v in r.items()},
                      "supera": bool(r["ic_inferior"] > 0)})
    df = pd.DataFrame(filas)
    df.to_csv(cfg.REPORTES / "comparacion_analisis3.csv", index=False)
    print(df, flush=True)
    return df


def aplicar_holm(analisis: str) -> pd.DataFrame:
    """Agrega valores p ajustados por Holm a las comparaciones secundarias de un análisis.

    La hipótesis principal (A0 frente a A3_M1 en AUC-ROC) queda fuera de la familia y sin
    ajuste (decisión D9). Guarda `reportes/holm_analisis{analisis}.csv`.
    """
    comp = pd.read_csv(cfg.REPORTES / f"comparacion_analisis{analisis}.csv")
    principal = (comp["referencia"] == "A0") & (comp["propuesto"] == "A3_M1") & (comp["metrica"] == "auc_roc")
    comp["familia"] = np.where(principal, "principal", "secundaria")
    comp["p_holm"] = comp["p_valor"]
    sec = ~principal
    comp.loc[sec, "p_holm"] = ev.correccion_holm(comp.loc[sec, "p_valor"].to_numpy())
    comp["significativa_holm"] = (comp["p_holm"] < 0.05) & (comp["diferencia_media"] > 0)
    comp.to_csv(cfg.REPORTES / f"holm_analisis{analisis}.csv", index=False)
    print(comp[["referencia", "metrica", "diferencia_media", "p_valor", "p_holm", "significativa_holm"]], flush=True)
    return comp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--todo", action="store_true", help="Ejecuta Análisis 1, Análisis 2, Análisis 3 y SHAP")
    parser.add_argument("--analisis", choices=("1", "2", "3"), default=None)
    parser.add_argument("--shap", action="store_true")
    parser.add_argument("--comparaciones", action="store_true",
                        help="Sin reentrenar: diferencia pareada del Análisis 3 y corrección de Holm de los Análisis 1 y 2")
    args = parser.parse_args()

    if args.comparaciones:
        comparar_analisis3_pareado()
        aplicar_holm("1")
        aplicar_holm("2")

    if args.todo or args.analisis == "1":
        correr_analisis1()
    if args.todo or args.analisis == "2":
        correr_analisis2()
    if args.todo or args.analisis == "3":
        correr_analisis3_y_shap(correr_shap=(args.todo or args.shap))


if __name__ == "__main__":
    main()
