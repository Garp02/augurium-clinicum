"""Modelo de referencia M0 (Elkin y Zhu, 2021) y escalón base A0 (`docs/diseno_prueba.md`).

Especificación experimental:
  - Cuatro algoritmos (`ALGORITMOS_M0`):
      * `mlp`:       perceptrón multicapa de 100 neuronas ocultas (`MLPClassifier`).
      * `rf`:        bosque aleatorio de 1000 árboles (`RandomForestClassifier`).
      * `xgboost`:   XGBoost (`XGBClassifier`), que también constituye el escalón **A0**.
      * `logistica`: regresión logística regularizada (`LogisticRegression`).
  - Por cada algoritmo se entrena un ensamble de **10 modelos sobre submuestras balanceadas 1:1**
    (`RandomUnderSampler` sin reemplazo), promediando sus probabilidades predichas y clasificando
    con umbral fijo `0.5`.
  - Hiperparámetros: búsqueda aleatoria de `cfg.N_CONFIG_BUSQUEDA` (20) configuraciones con
    validación cruzada estratificada de `cfg.N_PARTICIONES_BUSQUEDA` (3) particiones **dentro del
    entrenamiento de (rep 0, fold 0)**; se fijan para las 25 particiones con igual presupuesto.
  - Todo ajuste de `PreprocesadorM0` ocurre exclusivamente dentro de cada conjunto de entrenamiento.

Uso desde línea de comandos:
    python -m augurium.modelos_m0 --analisis 1
    python -m augurium.modelos_m0 --analisis 2
    python -m augurium.modelos_m0 --analisis 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from imblearn.under_sampling import RandomUnderSampler
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from augurium import caracteristicas_m0 as cm0
from augurium import config as cfg
from augurium import etiquetas
from augurium import evaluacion as ev

ALGORITMOS_M0: tuple[str, ...] = ("mlp", "rf", "xgboost", "logistica")

NOMBRES_MODELO_M0: dict[str, str] = {
    "mlp": "M0_MLP",
    "rf": "M0_RF",
    "xgboost": "M0_XGB",
    "logistica": "M0_LR",
}

N_SUBMUESTRAS_M0 = 10
UMBRAL_M0 = 0.5
N_ARBOLES_RF_M0 = 1000

# Espacios de búsqueda aleatoria (mismo presupuesto de 20 configuraciones por algoritmo)
ESPACIOS_HIPERPARAMETROS_M0: dict[str, dict[str, list[Any]]] = {
    "mlp": {
        "activation": ["relu", "tanh"],
        "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        "learning_rate_init": [5e-4, 1e-3, 3e-3, 1e-2],
        "batch_size": [64, 128, 256],
    },
    "rf": {
        "max_depth": [None, 10, 20, 30, 40],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", 0.2],
        "criterion": ["gini", "entropy"],
    },
    "xgboost": {
        "n_estimators": [150, 300, 500],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.02, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_lambda": [0.5, 1.0, 5.0],
    },
    "logistica": {
        "C": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        "penalty": ["l2", "l1"],
    },
}


# --------------------------------------------------------------------------------------
# Construcción de estimadores base y ensamble 1:1
# --------------------------------------------------------------------------------------
def construir_estimador_base(
    algoritmo: str,
    params: dict[str, Any] | None = None,
    semilla: int = cfg.SEMILLA_GLOBAL,
    n_arboles_rf: int = N_ARBOLES_RF_M0,
    n_tam_submuestra: int | None = None,
    n_jobs: int = 1,
) -> BaseEstimator:
    """Instancia un clasificador base de M0 respetando la arquitectura de la propuesta."""
    cfg_params = dict(params or {})

    if algoritmo == "mlp":
        cfg_params.pop("hidden_layer_sizes", None)
        usar_early = n_tam_submuestra is None or n_tam_submuestra >= 500
        if "batch_size" in cfg_params and n_tam_submuestra is not None:
            cfg_params["batch_size"] = min(int(cfg_params["batch_size"]), max(8, n_tam_submuestra // 2))
        return MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=cfg_params.pop("max_iter", 300),
            early_stopping=usar_early,
            n_iter_no_change=15,
            random_state=semilla,
            **cfg_params,
        )

    if algoritmo == "rf":
        cfg_params.pop("n_estimators", None)
        return RandomForestClassifier(
            n_estimators=int(n_arboles_rf),
            n_jobs=n_jobs,
            random_state=semilla,
            **cfg_params,
        )

    if algoritmo == "xgboost":
        n_est = int(cfg_params.pop("n_estimators", 300))
        return XGBClassifier(
            n_estimators=n_est,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=semilla,
            **cfg_params,
        )

    if algoritmo == "logistica":
        penal = cfg_params.pop("penalty", "l2")
        solver = "liblinear" if penal == "l1" else "lbfgs"
        return LogisticRegression(
            penalty=penal,
            solver=solver,
            max_iter=cfg_params.pop("max_iter", 1000),
            random_state=semilla,
            **cfg_params,
        )

    raise ValueError(f"Algoritmo desconocido '{algoritmo}'. Opciones: {ALGORITMOS_M0}")


class EnsambleSubmuestreoM0(BaseEstimator, ClassifierMixin):
    """Ensamble de `n_modelos` clasificadores entrenados sobre submuestras balanceadas 1:1."""

    def __init__(
        self,
        algoritmo: str = "xgboost",
        params_estimador: dict[str, Any] | None = None,
        n_modelos: int = N_SUBMUESTRAS_M0,
        umbral: float = UMBRAL_M0,
        n_arboles_rf: int = N_ARBOLES_RF_M0,
        n_jobs: int = 1,
        semilla: int = cfg.SEMILLA_GLOBAL,
    ) -> None:
        self.algoritmo = algoritmo
        self.params_estimador = params_estimador
        self.n_modelos = n_modelos
        self.umbral = umbral
        self.n_arboles_rf = n_arboles_rf
        self.n_jobs = n_jobs
        self.semilla = semilla

    def fit(self, X: np.ndarray, y: np.ndarray | pd.Series) -> EnsambleSubmuestreoM0:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)
        clases = np.unique(y_arr)
        if set(clases) != {0, 1}:
            raise ValueError(f"EnsambleSubmuestreoM0 requiere etiquetas binarias {{0, 1}}; recibió {clases}.")

        self.classes_ = np.array([0, 1], dtype=int)
        self.modelos_: list[BaseEstimator] = []
        self.tamanios_submuestra_: list[int] = []

        for k in range(int(self.n_modelos)):
            sem_k = int(self.semilla) + 1009 * (k + 1)
            rus = RandomUnderSampler(sampling_strategy=1.0, random_state=sem_k)
            X_sub, y_sub = rus.fit_resample(X_arr, y_arr)
            # Permutación determinista para que algoritmos sensibles al orden (MLP) no vean bloques por clase
            perm = np.random.default_rng(sem_k).permutation(len(y_sub))
            X_sub, y_sub = X_sub[perm], y_sub[perm]

            est = construir_estimador_base(
                self.algoritmo,
                params=self.params_estimador,
                semilla=sem_k,
                n_arboles_rf=self.n_arboles_rf,
                n_tam_submuestra=len(y_sub),
                n_jobs=self.n_jobs,
            )
            est.fit(X_sub, y_sub)
            self.modelos_.append(est)
            self.tamanios_submuestra_.append(int(len(y_sub)))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "modelos_"):
            raise RuntimeError("El ensamble debe entrenarse con `fit` antes de predecir.")
        X_arr = np.asarray(X, dtype=np.float32)
        acumulado = np.zeros((len(X_arr), 2), dtype=np.float64)
        for est in self.modelos_:
            acumulado += est.predict_proba(X_arr)
        return acumulado / len(self.modelos_)

    def puntaje(self, X: np.ndarray) -> np.ndarray:
        """Probabilidad media estimada de pertenecer a la clase positiva (`1`)."""
        return self.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.puntaje(X) >= float(self.umbral)).astype(int)


# --------------------------------------------------------------------------------------
# Búsqueda aleatoria de hiperparámetros sin fuga
# --------------------------------------------------------------------------------------
def _preparar_folds_internos(
    df_ent: pd.DataFrame,
    y_ent: np.ndarray,
    fabricante_preprocesador: Callable[[int], cm0.PreprocesadorM0],
    n_particiones_cv: int = cfg.N_PARTICIONES_BUSQUEDA,
    semilla: int = cfg.SEMILLA_GLOBAL,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precalcula las matrices (X_tr, y_tr, X_val, y_val) ajustando el preprocesador por fold interno."""
    skf = StratifiedKFold(n_splits=n_particiones_cv, shuffle=True, random_state=semilla)
    folds = []
    for j, (idx_tr, idx_val) in enumerate(skf.split(np.zeros(len(y_ent)), y_ent)):
        prep = fabricante_preprocesador(semilla + j)
        X_tr = prep.fit_transform(df_ent.iloc[idx_tr].reset_index(drop=True))
        X_val = prep.transform(df_ent.iloc[idx_val].reset_index(drop=True))
        folds.append((X_tr, y_ent[idx_tr], X_val, y_ent[idx_val]))
    return folds


def buscar_hiperparametros_m0(
    df_ent: pd.DataFrame,
    y_ent: np.ndarray | pd.Series,
    algoritmos: Sequence[str] = ALGORITMOS_M0,
    n_config: int = cfg.N_CONFIG_BUSQUEDA,
    n_particiones_cv: int = cfg.N_PARTICIONES_BUSQUEDA,
    n_modelos_ensamble: int = N_SUBMUESTRAS_M0,
    n_arboles_rf: int = N_ARBOLES_RF_M0,
    n_jobs: int = 1,
    semilla: int = cfg.SEMILLA_GLOBAL,
    fabricante_preprocesador: Callable[[int], cm0.PreprocesadorM0] | None = None,
    espacios: dict[str, dict[str, list[Any]]] | None = None,
    ruta_guardar: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Búsqueda aleatoria con el mismo presupuesto (`n_config`) para cada algoritmo de M0.

    El preprocesador se ajusta una sola vez por cada partición interna de CV (0 fuga de datos
    y reutilización exacta de características entre las configuraciones candidatas).
    """
    y_arr = np.asarray(y_ent, dtype=int)
    fab = fabricante_preprocesador or (lambda s: cm0.PreprocesadorM0(semilla=s))
    espacios_uso = espacios or ESPACIOS_HIPERPARAMETROS_M0

    folds_internos = _preparar_folds_internos(
        df_ent, y_arr, fab, n_particiones_cv=n_particiones_cv, semilla=semilla
    )

    seleccion: dict[str, dict[str, Any]] = {}
    for alg in algoritmos:
        espacio = espacios_uso[alg]
        candidatas = list(ParameterSampler(espacio, n_iter=n_config, random_state=semilla))
        mejor_auc = -np.inf
        mejor_cfg: dict[str, Any] = {}
        historial: list[dict[str, Any]] = []

        for idx_c, cand in enumerate(candidatas):
            aucs_fold = []
            for j, (X_tr, y_tr, X_val, y_val) in enumerate(folds_internos):
                ens = EnsambleSubmuestreoM0(
                    algoritmo=alg,
                    params_estimador=cand,
                    n_modelos=n_modelos_ensamble,
                    n_arboles_rf=n_arboles_rf,
                    n_jobs=n_jobs,
                    semilla=semilla + 100 * (idx_c + 1) + j,
                )
                ens.fit(X_tr, y_tr)
                aucs_fold.append(float(roc_auc_score(y_val, ens.puntaje(X_val))))

            media_auc = float(np.mean(aucs_fold))
            historial.append({"params": cand, "auc_roc_cv_media": round(media_auc, 6)})
            if media_auc > mejor_auc:
                mejor_auc = media_auc
                mejor_cfg = dict(cand)

        seleccion[alg] = {
            "mejores_params": mejor_cfg,
            "mejor_auc_roc_cv": round(mejor_auc, 6),
            "n_config_evaluadas": len(candidatas),
            "n_particiones_cv": n_particiones_cv,
        }

    if ruta_guardar is not None:
        ruta_guardar.parent.mkdir(parents=True, exist_ok=True)
        ruta_guardar.write_text(json.dumps(seleccion, indent=2, ensure_ascii=False))

    return seleccion


# --------------------------------------------------------------------------------------
# Evaluación en las 25 particiones (Análisis 1 y 2) y partición temporal (Análisis 3)
# --------------------------------------------------------------------------------------
def _alinear_con_particiones(df: pd.DataFrame, particiones: pd.DataFrame) -> pd.DataFrame:
    if len(df) != len(particiones) or set(df["nct_id"]) != set(particiones["nct_id"]):
        raise ValueError("El DataFrame y la tabla de particiones no contienen exactamente los mismos `nct_id`.")
    if (df["nct_id"].to_numpy() == particiones["nct_id"].to_numpy()).all():
        return df.reset_index(drop=True)
    return df.set_index("nct_id").loc[particiones["nct_id"]].reset_index()


def evaluar_m0_particiones(
    df_oro: pd.DataFrame,
    particiones: pd.DataFrame,
    columna_objetivo: str = "terminado",
    algoritmos: Sequence[str] = ALGORITMOS_M0,
    hiperparametros: dict[str, dict[str, Any]] | None = None,
    incluir_alias_a0: bool = True,
    n_config_busqueda: int = cfg.N_CONFIG_BUSQUEDA,
    n_particiones_busqueda: int = cfg.N_PARTICIONES_BUSQUEDA,
    n_modelos_ensamble: int = N_SUBMUESTRAS_M0,
    n_arboles_rf: int = N_ARBOLES_RF_M0,
    n_jobs: int = 1,
    semilla: int = cfg.SEMILLA_GLOBAL,
    fabricante_preprocesador: Callable[[int], cm0.PreprocesadorM0] | None = None,
    limite_particiones: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Ejecuta M0 sobre las particiones estratificadas (Análisis 1 o Análisis 2).

    Devuelve `(resultados_metricas, predicciones_oof, hiperparametros_usados)`.
    """
    df = _alinear_con_particiones(df_oro, particiones)
    y = df[columna_objetivo].to_numpy(dtype=int)
    fab = fabricante_preprocesador or (lambda s: cm0.PreprocesadorM0(libre_de_fuga=False, semilla=s))

    lista_particiones = list(ev.iterar_particiones(particiones))
    if not lista_particiones:
        raise ValueError("La tabla de particiones no contiene columnas `rep_*`.")

    # 1. Ajuste de hiperparámetros exclusivamente en el entrenamiento de (rep 0, fold 0)
    if hiperparametros is None:
        _, _, idx_ent_0, _ = lista_particiones[0]
        hiperparametros = buscar_hiperparametros_m0(
            df.iloc[idx_ent_0].reset_index(drop=True),
            y[idx_ent_0],
            algoritmos=algoritmos,
            n_config=n_config_busqueda,
            n_particiones_cv=n_particiones_busqueda,
            n_modelos_ensamble=n_modelos_ensamble,
            n_arboles_rf=n_arboles_rf,
            n_jobs=n_jobs,
            semilla=semilla,
            fabricante_preprocesador=fab,
        )

    if limite_particiones is not None:
        lista_particiones = lista_particiones[: int(limite_particiones)]

    filas_metricas: list[dict[str, Any]] = []
    bloques_pred: list[pd.DataFrame] = []

    # 2. Evaluación en cada par (repetición, partición)
    for orden_p, (rep, fold, idx_ent, idx_pru) in enumerate(lista_particiones):
        sem_fold = semilla + 10_000 * rep + 1_000 * fold
        prep = fab(sem_fold)
        X_ent = prep.fit_transform(df.iloc[idx_ent].reset_index(drop=True))
        X_pru = prep.transform(df.iloc[idx_pru].reset_index(drop=True))
        y_ent, y_pru = y[idx_ent], y[idx_pru]
        ids_pru = df.iloc[idx_pru]["nct_id"].to_numpy()

        for idx_a, alg in enumerate(algoritmos):
            params_alg = hiperparametros.get(alg, {}).get("mejores_params", hiperparametros.get(alg, {}))
            ens = EnsambleSubmuestreoM0(
                algoritmo=alg,
                params_estimador=params_alg,
                n_modelos=n_modelos_ensamble,
                umbral=UMBRAL_M0,
                n_arboles_rf=n_arboles_rf,
                n_jobs=n_jobs,
                semilla=sem_fold + 50 * (idx_a + 1),
            )
            ens.fit(X_ent, y_ent)
            puntajes = ens.puntaje(X_pru)
            met = ev.calcular_metricas(y_pru, puntajes, umbral=UMBRAL_M0)

            nombre_mod = NOMBRES_MODELO_M0.get(alg, alg)
            filas_metricas.append({"modelo": nombre_mod, "repeticion": rep, "particion": fold, **met})
            if incluir_alias_a0 and alg == "xgboost":
                filas_metricas.append({"modelo": "A0", "repeticion": rep, "particion": fold, **met})

            bloques_pred.append(pd.DataFrame({
                "nct_id": ids_pru,
                "repeticion": rep,
                "particion": fold,
                "y_real": y_pru,
                "modelo": nombre_mod,
                "puntaje": puntajes,
            }))
        print(f"[M0] Partición {orden_p + 1}/{len(lista_particiones)} (rep={rep}, fold={fold}) completada", flush=True)

    return pd.DataFrame(filas_metricas), pd.concat(bloques_pred, ignore_index=True), hiperparametros


def evaluar_m0_temporal(
    df_temporal: pd.DataFrame,
    columna_objetivo: str = "terminado",
    algoritmos: Sequence[str] = ALGORITMOS_M0,
    hiperparametros: dict[str, dict[str, Any]] | None = None,
    n_config_busqueda: int = cfg.N_CONFIG_BUSQUEDA,
    n_particiones_busqueda: int = cfg.N_PARTICIONES_BUSQUEDA,
    n_modelos_ensamble: int = N_SUBMUESTRAS_M0,
    n_arboles_rf: int = N_ARBOLES_RF_M0,
    n_bootstrap: int = cfg.N_BOOTSTRAP,
    n_jobs: int = 1,
    semilla: int = cfg.SEMILLA_GLOBAL,
    fabricante_preprocesador: Callable[[int], cm0.PreprocesadorM0] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Ejecuta M0 en la partición temporal libre de fuga del Análisis 3 (2000–2012 vs 2013–2017)."""
    if "conjunto" not in df_temporal.columns:
        raise ValueError("df_temporal debe incluir la columna `conjunto` ('entrenamiento' / 'prueba').")

    df_ent = df_temporal[df_temporal["conjunto"] == "entrenamiento"].reset_index(drop=True)
    df_pru = df_temporal[df_temporal["conjunto"] == "prueba"].reset_index(drop=True)
    if df_ent.empty or df_pru.empty:
        raise ValueError("Tanto entrenamiento como prueba deben ser no vacíos en el Análisis 3.")

    y_ent = df_ent[columna_objetivo].to_numpy(dtype=int)
    y_pru = df_pru[columna_objetivo].to_numpy(dtype=int)
    fab = fabricante_preprocesador or (lambda s: cm0.PreprocesadorM0(libre_de_fuga=True, semilla=s))

    if hiperparametros is None:
        hiperparametros = buscar_hiperparametros_m0(
            df_ent,
            y_ent,
            algoritmos=algoritmos,
            n_config=n_config_busqueda,
            n_particiones_cv=n_particiones_busqueda,
            n_modelos_ensamble=n_modelos_ensamble,
            n_arboles_rf=n_arboles_rf,
            n_jobs=n_jobs,
            semilla=semilla,
            fabricante_preprocesador=fab,
        )

    prep = fab(semilla)
    X_ent = prep.fit_transform(df_ent)
    X_pru = prep.transform(df_pru)

    funciones_boot = {
        "auc_roc": ev.roc_auc_score,
        "auc_pr": ev.average_precision_score,
        "exactitud_balanceada": lambda yt, pt: balanced_accuracy_score(yt, (pt >= UMBRAL_M0).astype(int)),
        "f1": lambda yt, pt: f1_score(yt, (pt >= UMBRAL_M0).astype(int), zero_division=0),
        "lift_20": ev.lift_superior,
    }

    filas_res: list[dict[str, Any]] = []
    bloques_pred: list[pd.DataFrame] = []

    for idx_a, alg in enumerate(algoritmos):
        params_alg = hiperparametros.get(alg, {}).get("mejores_params", hiperparametros.get(alg, {}))
        ens = EnsambleSubmuestreoM0(
            algoritmo=alg,
            params_estimador=params_alg,
            n_modelos=n_modelos_ensamble,
            umbral=UMBRAL_M0,
            n_arboles_rf=n_arboles_rf,
            n_jobs=n_jobs,
            semilla=semilla + 50 * (idx_a + 1),
        )
        ens.fit(X_ent, y_ent)
        puntajes = ens.puntaje(X_pru)

        nombre_mod = NOMBRES_MODELO_M0.get(alg, alg)
        fila: dict[str, Any] = {"modelo": nombre_mod}
        for nombre_m, fn_m in funciones_boot.items():
            est_p, ic_lo, ic_hi = ev.intervalo_bootstrap(y_pru, puntajes, fn_m, n=n_bootstrap, semilla=semilla)
            fila[nombre_m] = est_p
            fila[f"{nombre_m}_ic_inf"] = ic_lo
            fila[f"{nombre_m}_ic_sup"] = ic_hi
        filas_res.append(fila)

        bloques_pred.append(pd.DataFrame({
            "nct_id": df_pru["nct_id"].to_numpy(),
            "y_real": y_pru,
            "modelo": nombre_mod,
            "puntaje": puntajes,
        }))

    return pd.DataFrame(filas_res), pd.concat(bloques_pred, ignore_index=True), hiperparametros


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analisis", type=int, choices=(1, 2, 3), required=True, help="Número de análisis (1, 2 o 3)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Hilos por estimador (por omisión: -1)")
    parser.add_argument("--limite-particiones", type=int, default=None, help="Limitar número de particiones (pruebas)")
    args = parser.parse_args()

    cfg.REPORTES.mkdir(parents=True, exist_ok=True)
    if args.analisis == 1:
        df = pd.read_parquet(cfg.ORO / "tabla_replicacion.parquet")
        part = pd.read_parquet(cfg.REPORTES / "particiones_replicacion.parquet")
        res, pred, hip = evaluar_m0_particiones(df, part, n_jobs=args.n_jobs, limite_particiones=args.limite_particiones)
        res.to_csv(cfg.REPORTES / "resultados_m0_analisis1.csv", index=False)
        pred.to_parquet(cfg.REPORTES / "predicciones_m0_analisis1.parquet", index=False)
        (cfg.REPORTES / "hiperparametros_m0_analisis1.json").write_text(json.dumps(hip, indent=2, ensure_ascii=False))
    elif args.analisis == 2:
        df = pd.read_parquet(cfg.ORO / "tabla_replicacion.parquet")
        df_a2 = etiquetas.etiqueta_analisis2(df).sort_values("nct_id").reset_index(drop=True)
        ruta_part_a2 = cfg.REPORTES / "particiones_analisis2.parquet"
        part_a2 = (
            pd.read_parquet(ruta_part_a2)
            if ruta_part_a2.exists()
            else ev.asignar_particiones(df_a2["nct_id"], df_a2["bajo_reclutamiento"])
        )
        if not ruta_part_a2.exists():
            part_a2.to_parquet(ruta_part_a2, index=False)
        res, pred, hip = evaluar_m0_particiones(
            df_a2, part_a2, columna_objetivo="bajo_reclutamiento",
            n_jobs=args.n_jobs, limite_particiones=args.limite_particiones,
        )
        res.to_csv(cfg.REPORTES / "resultados_m0_analisis2.csv", index=False)
        pred.to_parquet(cfg.REPORTES / "predicciones_m0_analisis2.parquet", index=False)
        (cfg.REPORTES / "hiperparametros_m0_analisis2.json").write_text(json.dumps(hip, indent=2, ensure_ascii=False))
    else:
        df_tem = pd.read_parquet(cfg.ORO / "tabla_temporal.parquet")
        res, pred, hip = evaluar_m0_temporal(df_tem, n_jobs=args.n_jobs)
        res.to_csv(cfg.REPORTES / "resultados_m0_analisis3.csv", index=False)
        pred.to_parquet(cfg.REPORTES / "predicciones_m0_analisis3.parquet", index=False)
        (cfg.REPORTES / "hiperparametros_m0_analisis3.json").write_text(json.dumps(hip, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
