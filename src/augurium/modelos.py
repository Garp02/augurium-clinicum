"""Modelado y evaluación experimental (sección 3.4 de la propuesta y docs/diseno_prueba.md).

Implementa:
  - M0 (referencia Elkin y Zhu, 2021): MLP (100), RF (1000), XGBoost y Regresión Logística,
    cada uno como ensamble de 10 modelos sobre submuestras balanceadas 1:1 (umbral 0.5).
  - Ablación A0 -> A1 -> A2 -> A3 (= M1):
      * A0: Ensamble XGBoost de M0 (submuestreo 1:1).
      * A1: XGBoost con aprendizaje sensible al costo (`scale_pos_weight = n_neg / n_pos`).
      * A2: A1 + variables adicionales de la capa oro.
      * A3 = M1: A2 + embeddings PubMedBERT proyectados con PCA-100 dentro de cada fold y
        umbral óptimo que maximiza F1 sobre validación interna.
  - Búsqueda aleatoria de hiperparámetros (20 configuraciones, CV-3 en rep 0 / fold 0).
  - Evaluación pareada sobre las 25 particiones (`reportes/particiones_replicacion.parquet`)
    y evaluación temporal con intervalos bootstrap (Análisis 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from augurium import config as cfg
from augurium import evaluacion as ev
from augurium.texto import ProyectorEmbeddingsPCA

# Columnas que nunca son predictores tabulares (incluye fuga temporal H11/H12 en todos los análisis)
COLUMNAS_NO_PREDICTORAS = {
    "nct_id",
    "terminado",
    "bajo_reclutamiento",
    "conjunto",
    "why_stopped",
    "start_date",
    "completion_date",
    "primary_completion_date",
    "study_first_submitted_date",
    *cfg.COLUMNAS_FUGA_TEMPORAL,
}

# Subconjunto tabular base (M0 / A0 / A1) libre de enrollment/enrollment_type (H11)
COLUMNAS_BASE_M0 = {
    "pais_principal",
    "study_type",
    "phase",
    "number_of_arms",
    "number_of_groups",
    "has_dmc",
    "has_expanded_access",
    "is_fda_regulated_drug",
    "is_fda_regulated_device",
    "plan_to_share_ipd",
    "source_class",
    "gender",
    "sampling_method",
    "minimum_age",
    "maximum_age",
    "healthy_volunteers",
    "adult",
    "child",
    "older_adult",
    "allocation",
    "intervention_model",
    "observational_model",
    "primary_purpose",
    "time_perspective",
    "masking",
    "responsible_party_type",
    "patrocinador_principal_clase",
    "n_sitios",
    "n_paises",
    "n_colaboradores",
    "n_intervenciones",
    "n_desenlaces_primarios",
    "n_desenlaces_secundarios",
    "n_palabras_clave",
}


# --------------------------------------------------------------------------------------
# Ensamble con submuestreo 1:1 (M0 y A0)
# --------------------------------------------------------------------------------------
class EnsambleSubmuestreo(BaseEstimator, ClassifierMixin):
    """Entrena `n_modelos` copias del estimador base en submuestras 1:1 y promedia probabilidades."""

    def __init__(self, estimador: BaseEstimator, n_modelos: int = 10, semilla: int = cfg.SEMILLA_GLOBAL):
        self.estimador = estimador
        self.n_modelos = n_modelos
        self.semilla = semilla

    def fit(self, X: Any, y: np.ndarray) -> EnsambleSubmuestreo:
        y = np.asarray(y, dtype=int)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        if len(pos) == 0 or len(neg) == 0:
            raise ValueError("Se requieren ejemplos de ambas clases para el submuestreo 1:1")
        n_muestra = min(len(pos), len(neg))
        rng = np.random.default_rng(self.semilla)

        self.modelos_: list[BaseEstimator] = []
        for i in range(self.n_modelos):
            idx_pos = rng.choice(pos, size=n_muestra, replace=False)
            idx_neg = rng.choice(neg, size=n_muestra, replace=False)
            idx = np.concatenate([idx_pos, idx_neg])
            rng.shuffle(idx)
            m = clone(self.estimador)
            if "random_state" in m.get_params():
                m.set_params(random_state=self.semilla + i)
            m.fit(_indexar(X, idx), y[idx])
            self.modelos_.append(m)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        probs = np.mean([m.predict_proba(X)[:, 1] for m in self.modelos_], axis=0)
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _indexar(X: Any, idx: np.ndarray) -> Any:
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


# --------------------------------------------------------------------------------------
# Selección de columnas y preprocesamiento (ajustado dentro de cada fold)
# --------------------------------------------------------------------------------------
def columnas_tabulares(df: pd.DataFrame, conjunto: str = "m1") -> tuple[list[str], list[str]]:
    """Devuelve `(numericas, categoricas)` para `m0` (base) o `m1` (todas las tabulares de oro)."""
    candidatas = [
        c for c in df.columns
        if c not in COLUMNAS_NO_PREDICTORAS and not c.startswith("texto_")
    ]
    if conjunto == "m0":
        candidatas = [c for c in candidatas if c in COLUMNAS_BASE_M0]
    elif conjunto != "m1":
        raise ValueError(f"Conjunto desconocido: {conjunto!r} (usa 'm0' o 'm1')")

    numericas = [c for c in candidatas if pd.api.types.is_numeric_dtype(df[c].dtype)]
    categoricas = [c for c in candidatas if c not in numericas]
    return numericas, categoricas


def construir_preprocesador(
    numericas: list[str],
    categoricas: list[str],
    escalar: bool = True,
    min_frecuencia_cat: int = 10,
) -> ColumnTransformer:
    """Preprocesador tabular sin fuga (imputación por mediana + escalado + OneHot)."""
    pasos_num: list[tuple[str, Any]] = [("imputador", SimpleImputer(strategy="median"))]
    if escalar:
        pasos_num.append(("escalador", StandardScaler()))
    pipe_cat = Pipeline([
        ("imputador", SimpleImputer(strategy="constant", fill_value=cfg.CATEGORIA_FALTANTE)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frecuencia_cat, sparse_output=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(pasos_num), numericas),
            ("cat", pipe_cat, categoricas),
        ],
        remainder="drop",
    )


def _crear_xgboost(scale_pos_weight: float = 1.0, semilla: int = cfg.SEMILLA_GLOBAL, **kwargs: Any) -> BaseEstimator:
    from xgboost import XGBClassifier

    params = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=semilla,
    )
    params.update(kwargs)
    return XGBClassifier(**params)


def fabrica_modelos_m0(semilla: int = cfg.SEMILLA_GLOBAL, n_submuestras: int = 10) -> dict[str, BaseEstimator]:
    """Los cuatro algoritmos de M0 (Elkin y Zhu, 2021), cada uno con 10 submuestras 1:1."""
    return {
        "M0_logreg": EnsambleSubmuestreo(
            LogisticRegression(max_iter=1000, random_state=semilla), n_modelos=n_submuestras, semilla=semilla
        ),
        "M0_mlp": EnsambleSubmuestreo(
            MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, early_stopping=True, random_state=semilla),
            n_modelos=n_submuestras,
            semilla=semilla,
        ),
        "M0_rf": EnsambleSubmuestreo(
            RandomForestClassifier(n_estimators=1000, n_jobs=-1, random_state=semilla),
            n_modelos=n_submuestras,
            semilla=semilla,
        ),
        "M0_xgb": EnsambleSubmuestreo(_crear_xgboost(semilla=semilla), n_modelos=n_submuestras, semilla=semilla),
    }


def peso_clase_positiva(y: np.ndarray) -> float:
    """`n_completados / n_terminados` para aprendizaje sensible al costo (A1, A2, A3)."""
    y = np.asarray(y, dtype=int)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0:
        raise ValueError("No hay positivos en y para calcular scale_pos_weight")
    return neg / pos


# --------------------------------------------------------------------------------------
# Búsqueda de hiperparámetros y umbral interno
# --------------------------------------------------------------------------------------
def buscar_hiperparametros(
    estimador: BaseEstimator,
    espacio: dict[str, list[Any]],
    X_ent: Any,
    y_ent: np.ndarray,
    n_iter: int = cfg.N_CONFIG_BUSQUEDA,
    cv: int = cfg.N_PARTICIONES_BUSQUEDA,
    semilla: int = cfg.SEMILLA_GLOBAL,
) -> tuple[BaseEstimator, dict[str, Any]]:
    """Búsqueda aleatoria de `n_iter` configuraciones con CV estratificada de `cv` particiones."""
    busqueda = RandomizedSearchCV(
        estimator=estimador,
        param_distributions=espacio,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=semilla),
        random_state=semilla,
        n_jobs=1,
        refit=True,
    )
    busqueda.fit(X_ent, y_ent)
    return busqueda.best_estimator_, dict(busqueda.best_params_)


def ajustar_umbral_interno(
    estimador: BaseEstimator,
    X_ent: Any,
    y_ent: np.ndarray,
    fraccion_val: float = 0.15,
    semilla: int = cfg.SEMILLA_GLOBAL,
) -> float:
    """Estima el umbral que maximiza F1 usando una partición interna del entrenamiento."""
    y_ent = np.asarray(y_ent, dtype=int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=fraccion_val, random_state=semilla)
    idx_sub, idx_val = next(sss.split(np.zeros(len(y_ent)), y_ent))
    m = clone(estimador)
    m.fit(_indexar(X_ent, idx_sub), y_ent[idx_sub])
    puntaje_val = m.predict_proba(_indexar(X_ent, idx_val))[:, 1]
    return ev.umbral_max_f1(y_ent[idx_val], puntaje_val)


# --------------------------------------------------------------------------------------
# Evaluación pareada (25 particiones) y temporal (Análisis 3)
# --------------------------------------------------------------------------------------
@dataclass
class EspecificacionModelo:
    nombre: str
    estimador: BaseEstimator
    conjunto_variables: str = "m1"  # "m0" o "m1"
    escalar: bool = True
    usar_embeddings: bool = False
    ajustar_umbral: bool = False
    n_componentes_pca: int = 100
    sensible_al_costo: bool = False


def _preparar_fold(
    df_ent: pd.DataFrame,
    df_pru: pd.DataFrame,
    spec: EspecificacionModelo,
    emb_ent: np.ndarray | None = None,
    emb_pru: np.ndarray | None = None,
    min_frecuencia_cat: int = 10,
) -> tuple[Any, Any]:
    num, cat = columnas_tabulares(df_ent, conjunto=spec.conjunto_variables)
    prep = construir_preprocesador(num, cat, escalar=spec.escalar, min_frecuencia_cat=min_frecuencia_cat)
    X_ent = prep.fit_transform(df_ent)
    X_pru = prep.transform(df_pru)

    if spec.usar_embeddings:
        if emb_ent is None or emb_pru is None:
            raise ValueError(f"El modelo {spec.nombre} requiere matriz de embeddings")
        pca = ProyectorEmbeddingsPCA(n_componentes=spec.n_componentes_pca, semilla=cfg.SEMILLA_GLOBAL)
        E_ent = pca.fit_transform(emb_ent)
        E_pru = pca.transform(emb_pru)
        if sparse.issparse(X_ent):
            X_ent = sparse.hstack([X_ent, sparse.csr_matrix(E_ent)], format="csr")
            X_pru = sparse.hstack([X_pru, sparse.csr_matrix(E_pru)], format="csr")
        else:
            X_ent = np.hstack([X_ent, E_ent])
            X_pru = np.hstack([X_pru, E_pru])
    return X_ent, X_pru


def _ajustar_y_predecir(
    spec: EspecificacionModelo,
    X_ent: Any,
    y_ent: np.ndarray,
    X_pru: Any,
    semilla_fold: int,
) -> tuple[np.ndarray, float]:
    modelo = clone(spec.estimador)
    if spec.sensible_al_costo and "scale_pos_weight" in modelo.get_params():
        modelo.set_params(scale_pos_weight=peso_clase_positiva(y_ent))
    umbral = ajustar_umbral_interno(modelo, X_ent, y_ent, semilla=semilla_fold) if spec.ajustar_umbral else 0.5
    modelo.fit(X_ent, y_ent)
    puntaje = modelo.predict_proba(X_pru)[:, 1]
    return puntaje, umbral


def evaluar_cv_repetida(
    df: pd.DataFrame,
    particiones: pd.DataFrame,
    especificaciones: list[EspecificacionModelo],
    objetivo: str = "terminado",
    embeddings: pd.DataFrame | None = None,
    min_frecuencia_cat: int = 10,
) -> pd.DataFrame:
    """Evalúa una lista de modelos sobre las mismas particiones (25 pares en el diseño final)."""
    ids_df = set(df["nct_id"])
    ids_part = set(particiones["nct_id"])
    if ids_df != ids_part or len(df) != len(particiones):
        raise ValueError(
            f"Los identificadores nct_id de df ({len(df)}) y particiones ({len(particiones)}) no coinciden "
            f"(solo en df: {len(ids_df - ids_part)}, solo en particiones: {len(ids_part - ids_df)})"
        )
    df_ord = df.set_index("nct_id").loc[particiones["nct_id"]].reset_index()
    y = df_ord[objetivo].to_numpy(dtype=int)

    emb_mat = None
    if embeddings is not None:
        cols_emb = [c for c in embeddings.columns if c != "nct_id"]
        emb_mat = embeddings.set_index("nct_id").loc[particiones["nct_id"], cols_emb].to_numpy(dtype=np.float32)

    filas = []
    for rep, k, idx_ent, idx_pru in ev.iterar_particiones(particiones):
        df_ent, df_pru = df_ord.iloc[idx_ent], df_ord.iloc[idx_pru]
        y_ent, y_pru = y[idx_ent], y[idx_pru]
        e_ent = emb_mat[idx_ent] if emb_mat is not None else None
        e_pru = emb_mat[idx_pru] if emb_mat is not None else None

        for spec in especificaciones:
            X_ent, X_pru = _preparar_fold(df_ent, df_pru, spec, e_ent, e_pru, min_frecuencia_cat=min_frecuencia_cat)
            puntaje, umbral = _ajustar_y_predecir(spec, X_ent, y_ent, X_pru, semilla_fold=rep * 10 + k)
            metricas = ev.calcular_metricas(y_pru, puntaje, umbral=umbral)
            filas.append({
                "modelo": spec.nombre,
                "repeticion": rep,
                "particion": k,
                "umbral": round(umbral, 4),
                **metricas,
            })
    return pd.DataFrame(filas)


def evaluar_temporal(
    df: pd.DataFrame,
    especificaciones: list[EspecificacionModelo],
    objetivo: str = "terminado",
    embeddings: pd.DataFrame | None = None,
    n_bootstrap: int = cfg.N_BOOTSTRAP,
    min_frecuencia_cat: int = 10,
) -> pd.DataFrame:
    """Evaluación temporal del Análisis 3 con intervalos bootstrap estratificados."""
    df_ent = df[df["conjunto"] == "entrenamiento"].reset_index(drop=True)
    df_pru = df[df["conjunto"] == "prueba"].reset_index(drop=True)
    y_ent = df_ent[objetivo].to_numpy(dtype=int)
    y_pru = df_pru[objetivo].to_numpy(dtype=int)

    e_ent = e_pru = None
    if embeddings is not None:
        cols_emb = [c for c in embeddings.columns if c != "nct_id"]
        emb_idx = embeddings.set_index("nct_id")
        e_ent = emb_idx.loc[df_ent["nct_id"], cols_emb].to_numpy(dtype=np.float32)
        e_pru = emb_idx.loc[df_pru["nct_id"], cols_emb].to_numpy(dtype=np.float32)

    filas = []
    for spec in especificaciones:
        X_ent, X_pru = _preparar_fold(df_ent, df_pru, spec, e_ent, e_pru, min_frecuencia_cat=min_frecuencia_cat)
        puntaje, umbral = _ajustar_y_predecir(spec, X_ent, y_ent, X_pru, semilla_fold=cfg.SEMILLA_GLOBAL)
        for metrica in ev.METRICAS:
            fn = lambda yt, ps, m=metrica, u=umbral: ev.calcular_metricas(yt, ps, umbral=u)[m]
            est, lo, hi = ev.intervalo_bootstrap(y_pru, puntaje, fn, n=n_bootstrap, semilla=cfg.SEMILLA_GLOBAL)
            filas.append({
                "modelo": spec.nombre,
                "metrica": metrica,
                "estimacion": round(est, 4),
                "ic_inferior": round(lo, 4),
                "ic_superior": round(hi, 4),
                "umbral": round(umbral, 4),
            })
    return pd.DataFrame(filas)
