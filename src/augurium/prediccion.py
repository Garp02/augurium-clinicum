"""Módulo de predicción prospectiva e interpretabilidad individual para despliegue (sección 6).

Objetivo del negocio (sección 1.1):
  Asignar a cada protocolo clínico, **únicamente con la información disponible al momento de
  registrarlo**, una probabilidad de terminación anticipada, una bandera operativa de tamizaje
  temprano (pertenencia al 20 % de protocolos de mayor riesgo) y las características concretas
  del diseño que más elevan o reducen ese riesgo (valores SHAP).

Garantías contra fuga de información:
  1. Descarta automáticamente cualquier variable en `cfg.COLUMNAS_FUGA_TEMPORAL` (`enrollment`
     final, `completion_date`, `why_stopped`, `duracion_planeada_dias`, etc.) tanto al entrenar
     como al puntuar un nuevo protocolo.
  2. Filtra menciones de terminación en los campos de texto (`limpieza.quitar_vocabulario_terminacion`).
  3. Normaliza fichas crudas (diccionario JSON o DataFrame parcial) al esquema de la capa oro.

Uso desde línea de comandos:
  # 1. Entrenar y empaquetar el artefacto de despliegue sobre la cohorte libre de fuga:
  python -m augurium.prediccion entrenar --entrada data/oro/tabla_temporal.parquet \
      --salida reportes/predictor_despliegue.joblib

  # 2. Evaluar un protocolo nuevo desde un archivo JSON:
  python -m augurium.prediccion predecir --modelo reportes/predictor_despliegue.joblib \
      --protocolo protocolo.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import shap
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb
from xgboost import XGBClassifier

from augurium import config as cfg
from augurium import evaluacion as ev
from augurium import limpieza, oro
from augurium.texto import ProyectorEmbeddingsPCA, construir_transformador_tfidf, concatenar_textos

COLUMNAS_EXCLUIDAS_DESPLIEGUE: frozenset[str] = (
    frozenset(cfg.COLUMNAS_FUGA_TEMPORAL)
    | {
        "nct_id",
        "terminado",
        "bajo_reclutamiento",
        "conjunto",
        "start_date",
        "study_first_submitted_date",
    }
)


@dataclass
class FactorRiesgo:
    variable: str
    valor_entrada: Any
    contribucion_shap: float
    direccion: str  # "aumenta_riesgo" | "reduce_riesgo"


@dataclass
class ResultadoPrediccion:
    nct_id: str
    probabilidad_terminacion: float
    prediccion_binaria: int
    alerta_alto_riesgo_top20: bool
    percentil_riesgo: float
    nivel_riesgo: str
    umbral_clasificacion: float
    umbral_top20: float
    factores_principales: list[FactorRiesgo]

    def como_diccionario(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Normalización de fichas crudas de protocolo al esquema prospectivo de capa oro
# --------------------------------------------------------------------------------------
def preparar_ficha_protocolo(entrada: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Convierte un diccionario o DataFrame de protocolo crudo al esquema limpio libre de fuga."""
    df = pd.DataFrame([entrada]) if isinstance(entrada, dict) else entrada.copy()
    df = df.reset_index(drop=True)

    if "nct_id" not in df.columns:
        df["nct_id"] = [f"PROTOCOLO_{i + 1:04d}" for i in range(len(df))]

    # Renombres amigables si el usuario pasa nombres originales de ClinicalTrials.gov / AACT
    mapa_textos = {
        "brief_title": "texto_titulo_breve",
        "official_title": "texto_titulo_oficial",
        "brief_summary": "texto_resumen_breve",
        "detailed_description": "texto_descripcion_detallada",
        "criteria": "texto_criterios",
        "keywords": "texto_palabras_clave",
    }
    for origen, destino in mapa_textos.items():
        if origen in df.columns and destino not in df.columns:
            df = df.rename(columns={origen: destino})

    # Derivar variables temporales de registro si vienen fechas crudas
    if "start_date" in df.columns:
        inicio = pd.to_datetime(df["start_date"], errors="coerce")
        if "anio_inicio" not in df.columns:
            df["anio_inicio"] = inicio.dt.year.astype("Int64")
        if "mes_inicio" not in df.columns:
            df["mes_inicio"] = inicio.dt.month.astype("Int64")
        if "study_first_submitted_date" in df.columns and "retraso_registro_dias" not in df.columns:
            envio = pd.to_datetime(df["study_first_submitted_date"], errors="coerce")
            df["retraso_registro_dias"] = (envio - inicio).dt.days.astype("Float64")

    # Convertir edades en texto ("18 Years") si no vienen ya en años numéricos
    for col_edad in ("minimum_age", "maximum_age"):
        if col_edad in df.columns and not pd.api.types.is_numeric_dtype(df[col_edad].dtype):
            serie_num = pd.to_numeric(df[col_edad], errors="coerce")
            convertida = limpieza.edad_en_anios(df[col_edad].astype("string"))
            df[col_edad] = serie_num.fillna(convertida).astype("Float64")

    if "minimum_age" in df.columns and "maximum_age" in df.columns and "rango_edad" not in df.columns:
        rango = pd.to_numeric(df["maximum_age"], errors="coerce") - pd.to_numeric(df["minimum_age"], errors="coerce")
        df["rango_edad"] = rango.mask(rango < 0).astype("Float64")

    if "n_sitios" in df.columns and "es_multicentrico" not in df.columns:
        df["es_multicentrico"] = (pd.to_numeric(df["n_sitios"], errors="coerce").fillna(0) > 1).astype("boolean")
    if "n_paises" in df.columns and "es_multinacional" not in df.columns:
        df["es_multinacional"] = (pd.to_numeric(df["n_paises"], errors="coerce").fillna(0) > 1).astype("boolean")

    for col_txt, col_len in (
        ("texto_resumen_breve", "longitud_resumen_breve"),
        ("texto_descripcion_detallada", "longitud_descripcion_detallada"),
        ("texto_criterios", "longitud_criterios"),
    ):
        if col_txt in df.columns and col_len not in df.columns:
            df[col_len] = df[col_txt].astype("string").str.len().fillna(0).astype("Int64")

    if "texto_criterios" in df.columns and "n_criterios_inclusion" not in df.columns:
        conteos = df["texto_criterios"].map(oro._contar_criterios)
        df["n_criterios_inclusion"] = pd.Series([c[0] for c in conteos], index=df.index, dtype="Int64")
        df["n_criterios_exclusion"] = pd.Series([c[1] for c in conteos], index=df.index, dtype="Int64")

    # Homologar booleanos a categoría ternaria TRUE / FALSE / MISSING
    df = oro.normalizar_booleanos_a_categoria(df)

    # Limpiar vocabulario de terminación en textos y eliminar estrictamente fuga temporal
    for col_txt in oro.COLUMNAS_TEXTO_ORO:
        if col_txt in df.columns:
            df[col_txt] = limpieza.quitar_vocabulario_terminacion(df[col_txt], quitar_oracion=True)

    fuga_presente = [c for c in cfg.COLUMNAS_FUGA_TEMPORAL if c in df.columns]
    if fuga_presente:
        df = df.drop(columns=fuga_presente)

    return df


# --------------------------------------------------------------------------------------
# Predictor prospectivo empaquetable con explicaciones SHAP
# --------------------------------------------------------------------------------------
class PredictorProtocolo:
    """Modelo prospectivo empaquetado con umbrales operativos y motor de atribuciones SHAP."""

    def __init__(
        self,
        max_tfidf: int = 200,
        n_componentes_pca_bert: int = 100,
        min_frecuencia_cat: int = 5,
        fraccion_alerta: float = cfg.FRACCION_LIFT,
        params_xgb: dict[str, Any] | None = None,
        semilla: int = cfg.SEMILLA_GLOBAL,
    ) -> None:
        self.max_tfidf = max_tfidf
        self.n_componentes_pca_bert = n_componentes_pca_bert
        self.min_frecuencia_cat = min_frecuencia_cat
        self.fraccion_alerta = fraccion_alerta
        self.params_xgb = params_xgb
        self.semilla = semilla

    def _asegurar_columnas_entrenamiento(self, df: pd.DataFrame) -> pd.DataFrame:
        out = preparar_ficha_protocolo(df)
        for col in self.columnas_num_:
            if col not in out.columns:
                out[col] = np.nan
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        for col in self.columnas_cat_:
            if col not in out.columns:
                out[col] = cfg.CATEGORIA_FALTANTE
            out[col] = out[col].astype("string").fillna(cfg.CATEGORIA_FALTANTE).astype(object)
        return out

    def _construir_matriz(
        self,
        df: pd.DataFrame,
        ajustar: bool = False,
        embeddings_bert: np.ndarray | None = None,
    ) -> np.ndarray:
        bloques: list[np.ndarray] = []

        # 1. Bloque tabular (numéricas + categóricas)
        if ajustar:
            pasos_num = [
                ("imputador", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("escalador", StandardScaler()),
            ]
            pasos_cat = [
                ("imputador", SimpleImputer(strategy="constant", fill_value=cfg.CATEGORIA_FALTANTE)),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=self.min_frecuencia_cat,
                    sparse_output=False,
                    dtype=np.float32,
                )),
            ]
            transformadores = []
            if self.columnas_num_:
                transformadores.append(("num", Pipeline(pasos_num), self.columnas_num_))
            if self.columnas_cat_:
                transformadores.append(("cat", Pipeline(pasos_cat), self.columnas_cat_))
            self.preprocesador_tab_ = ColumnTransformer(transformadores, remainder="drop")
            X_tab = self.preprocesador_tab_.fit_transform(df) if transformadores else np.empty((len(df), 0), dtype=np.float32)
            self.nombres_tab_ = (
                list(self.preprocesador_tab_.get_feature_names_out()) if transformadores else []
            )
        else:
            X_tab = (
                self.preprocesador_tab_.transform(df)
                if (self.columnas_num_ or self.columnas_cat_)
                else np.empty((len(df), 0), dtype=np.float32)
            )
        if sparse.issparse(X_tab):
            X_tab = X_tab.toarray()
        bloques.append(np.asarray(X_tab, dtype=np.float32))

        # 2. Bloque TF-IDF de respaldo/complemento sobre textos limpios
        if self.max_tfidf > 0:
            textos = concatenar_textos(df).tolist()
            if ajustar:
                self.tfidf_ = None
                self.nombres_tfidf_: list[str] = []
                if any(t.strip() for t in textos):
                    vec = construir_transformador_tfidf(max_features=self.max_tfidf, min_df=1)
                    try:
                        X_txt = vec.fit_transform(textos).toarray().astype(np.float32)
                        self.tfidf_ = vec
                        self.nombres_tfidf_ = [f"tfidf__{t}" for t in vec.get_feature_names_out()]
                        bloques.append(X_txt)
                    except ValueError:
                        self.tfidf_ = None
            elif self.tfidf_ is not None:
                bloques.append(self.tfidf_.transform(textos).toarray().astype(np.float32))

        # 3. Bloque opcional PubMedBERT proyectado con PCA-100
        if ajustar:
            self.proyector_bert_: ProyectorEmbeddingsPCA | None = None
            self.nombres_bert_: list[str] = []
            if embeddings_bert is not None:
                self.proyector_bert_ = ProyectorEmbeddingsPCA(
                    n_componentes=self.n_componentes_pca_bert, semilla=self.semilla
                )
                Z_bert = self.proyector_bert_.fit_transform(embeddings_bert)
                self.nombres_bert_ = [f"pubmedbert_pca__{i:03d}" for i in range(Z_bert.shape[1])]
                bloques.append(Z_bert)
        elif self.proyector_bert_ is not None:
            if embeddings_bert is None:
                raise ValueError("Este predictor se entrenó con embeddings PubMedBERT; debes proporcionarlos al predecir.")
            bloques.append(self.proyector_bert_.transform(embeddings_bert))

        if ajustar:
            self.feature_names_ = [*self.nombres_tab_, *(getattr(self, "nombres_tfidf_", [])), *self.nombres_bert_]

        return np.hstack(bloques).astype(np.float32, copy=False)

    def fit(
        self,
        df_oro: pd.DataFrame,
        y: np.ndarray | pd.Series | None = None,
        columna_objetivo: str = "terminado",
        embeddings_bert: np.ndarray | None = None,
    ) -> PredictorProtocolo:
        """Ajusta el predictor prospectivo libre de fuga, umbrales operativos y referencia SHAP."""
        y_vec = (
            np.asarray(y, dtype=int)
            if y is not None
            else df_oro[columna_objetivo].to_numpy(dtype=int)
        )
        limpio = preparar_ficha_protocolo(df_oro)

        candidatas = [
            c for c in limpio.columns
            if c not in COLUMNAS_EXCLUIDAS_DESPLIEGUE and not c.startswith("texto_")
        ]
        self.columnas_num_ = [c for c in candidatas if pd.api.types.is_numeric_dtype(limpio[c].dtype)]
        self.columnas_cat_ = [c for c in candidatas if c not in self.columnas_num_]

        # Validamos que ninguna variable con fuga temporal permanezca activa
        fuga = (set(self.columnas_num_) | set(self.columnas_cat_)) & set(cfg.COLUMNAS_FUGA_TEMPORAL)
        if fuga:
            raise AssertionError(f"Columnas con fuga temporal detectadas en PredictorProtocolo: {sorted(fuga)}")

        limpio = self._asegurar_columnas_entrenamiento(limpio)

        # Calibración interna sin fuga del umbral F1 y del cuantil top 20 %
        pos = int((y_vec == 1).sum())
        neg = int((y_vec == 0).sum())
        if pos == 0 or neg == 0:
            raise ValueError("Se requieren ambas clases {0, 1} para entrenar PredictorProtocolo.")

        cfg_xgb = dict(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=neg / pos,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=self.semilla,
        )
        if self.params_xgb:
            cfg_xgb.update(self.params_xgb)

        if len(y_vec) >= 30 and pos >= 4 and neg >= 4:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=self.semilla)
            idx_sub, idx_val = next(sss.split(np.zeros(len(y_vec)), y_vec))
            emb_sub = embeddings_bert[idx_sub] if embeddings_bert is not None else None
            emb_val = embeddings_bert[idx_val] if embeddings_bert is not None else None

            X_sub = self._construir_matriz(limpio.iloc[idx_sub].reset_index(drop=True), ajustar=True, embeddings_bert=emb_sub)
            X_val = self._construir_matriz(limpio.iloc[idx_val].reset_index(drop=True), ajustar=False, embeddings_bert=emb_val)

            mod_val = XGBClassifier(**{**cfg_xgb, "scale_pos_weight": int((y_vec[idx_sub] == 0).sum()) / max(1, int((y_vec[idx_sub] == 1).sum()))})
            mod_val.fit(X_sub, y_vec[idx_sub])
            puntajes_cal = mod_val.predict_proba(X_val)[:, 1]
            self.umbral_clasificacion_ = float(ev.umbral_max_f1(y_vec[idx_val], puntajes_cal))
            self.puntajes_referencia_ = np.sort(puntajes_cal.astype(np.float32))
        else:
            self.umbral_clasificacion_ = 0.5
            self.puntajes_referencia_ = np.array([], dtype=np.float32)

        # Ajuste final sobre la totalidad de los datos de entrenamiento disponibles
        X_total = self._construir_matriz(limpio, ajustar=True, embeddings_bert=embeddings_bert)
        self.modelo_ = XGBClassifier(**cfg_xgb)
        self.modelo_.fit(X_total, y_vec)

        if len(self.puntajes_referencia_) == 0:
            self.puntajes_referencia_ = np.sort(self.modelo_.predict_proba(X_total)[:, 1].astype(np.float32))

        self.umbral_top20_ = float(np.quantile(self.puntajes_referencia_, 1.0 - self.fraccion_alerta))
        rng = np.random.default_rng(self.semilla)
        idx_bg = rng.choice(len(X_total), size=min(128, len(X_total)), replace=False)
        self.X_fondo_ = X_total[idx_bg]
        return self

    def _nombre_legible(self, nombre_interno: str) -> tuple[str, str | None]:
        """Devuelve `(nombre_limpio, columna_origen)` a partir del nombre del transformador."""
        if nombre_interno.startswith("num__"):
            col = nombre_interno[len("num__"):]
            return col, col
        if nombre_interno.startswith("cat__"):
            resto = nombre_interno[len("cat__"):]
            for col in sorted(self.columnas_cat_, key=len, reverse=True):
                pref = f"{col}_"
                if resto.startswith(pref):
                    return f"{col}={resto[len(pref):]}", col
            return resto, None
        return nombre_interno, None

    def _calcular_shap(self, X: np.ndarray) -> np.ndarray:
        """Valores TreeSHAP exactos (usa el motor nativo de XGBoost 3.x; respaldo en `shap`)."""
        if isinstance(self.modelo_, XGBClassifier):
            dmat = xgb.DMatrix(np.asarray(X, dtype=np.float32))
            contribs = self.modelo_.get_booster().predict(dmat, pred_contribs=True)
            # La última columna corresponde al término base (bias); las primeras d son TreeSHAP exactos
            return np.asarray(contribs[:, :-1], dtype=np.float64)
        explicador = shap.TreeExplainer(self.modelo_)
        valores = explicador.shap_values(X)
        arr = np.asarray(valores, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        return arr

    def predecir_protocolos(
        self,
        entrada: dict[str, Any] | pd.DataFrame,
        embeddings_bert: np.ndarray | None = None,
        top_k_factores: int = 5,
    ) -> list[ResultadoPrediccion]:
        """Evalúa uno o varios protocolos y explica sus principales impulsores de riesgo con SHAP."""
        df_prep = self._asegurar_columnas_entrenamiento(entrada)
        X = self._construir_matriz(df_prep, ajustar=False, embeddings_bert=embeddings_bert)
        probs = self.modelo_.predict_proba(X)[:, 1]
        matriz_shap = self._calcular_shap(X)

        resultados: list[ResultadoPrediccion] = []
        ref = self.puntajes_referencia_
        for i in range(len(df_prep)):
            p = float(probs[i])
            alerta = bool(p >= self.umbral_top20_)
            percentil = float(100.0 * np.searchsorted(ref, p, side="right") / max(1, len(ref)))
            if alerta:
                nivel = "ALTO (Top 20 %)"
            elif percentil >= 50.0:
                nivel = "MODERADO"
            else:
                nivel = "BAJO"

            contrib_i = matriz_shap[i]
            orden_idx = np.argsort(-np.abs(contrib_i))[: max(1, int(top_k_factores))]
            factores: list[FactorRiesgo] = []
            for j in orden_idx:
                etiqueta, col_origen = self._nombre_legible(self.feature_names_[j])
                val_orig: Any = None
                if col_origen and col_origen in df_prep.columns:
                    v = df_prep.iloc[i][col_origen]
                    val_orig = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
                c_val = float(contrib_i[j])
                factores.append(FactorRiesgo(
                    variable=etiqueta,
                    valor_entrada=val_orig,
                    contribucion_shap=round(c_val, 5),
                    direccion="aumenta_riesgo" if c_val >= 0 else "reduce_riesgo",
                ))

            resultados.append(ResultadoPrediccion(
                nct_id=str(df_prep.iloc[i]["nct_id"]),
                probabilidad_terminacion=round(p, 4),
                prediccion_binaria=int(p >= self.umbral_clasificacion_),
                alerta_alto_riesgo_top20=alerta,
                percentil_riesgo=round(percentil, 2),
                nivel_riesgo=nivel,
                umbral_clasificacion=round(self.umbral_clasificacion_, 4),
                umbral_top20=round(self.umbral_top20_, 4),
                factores_principales=factores,
            ))
        return resultados

    def predecir_uno(
        self,
        protocolo: dict[str, Any],
        embedding_bert: np.ndarray | None = None,
        top_k_factores: int = 5,
    ) -> ResultadoPrediccion:
        emb = embedding_bert.reshape(1, -1) if embedding_bert is not None and embedding_bert.ndim == 1 else embedding_bert
        return self.predecir_protocolos(protocolo, embeddings_bert=emb, top_k_factores=top_k_factores)[0]

    def importancia_global_shap(
        self,
        df: pd.DataFrame,
        embeddings_bert: np.ndarray | None = None,
        max_muestras: int = 1000,
    ) -> pd.DataFrame:
        """Importancia global media `|SHAP|` sobre un conjunto de protocolos."""
        df_sub = df.sample(n=min(max_muestras, len(df)), random_state=self.semilla) if len(df) > max_muestras else df
        emb_sub = None
        if embeddings_bert is not None:
            emb_sub = embeddings_bert[df_sub.index.to_numpy()] if len(df) > max_muestras else embeddings_bert
        df_prep = self._asegurar_columnas_entrenamiento(df_sub)
        X = self._construir_matriz(df_prep, ajustar=False, embeddings_bert=emb_sub)
        vals = np.abs(self._calcular_shap(X)).mean(axis=0)
        tabla = pd.DataFrame({
            "variable": [self._nombre_legible(n)[0] for n in self.feature_names_],
            "importancia_shap_media": vals.round(6),
        }).sort_values("importancia_shap_media", ascending=False).reset_index(drop=True)
        return tabla

    def guardar(self, ruta: Path) -> Path:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, ruta)
        return ruta

    @classmethod
    def cargar(cls, ruta: Path) -> PredictorProtocolo:
        obj = joblib.load(ruta)
        if not isinstance(obj, cls):
            raise TypeError(f"El archivo {ruta} no contiene una instancia de PredictorProtocolo.")
        return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="comando", required=True)

    p_ent = sub.add_parser("entrenar", help="Entrena y guarda el predictor prospectivo libre de fuga")
    p_ent.add_argument("--entrada", type=Path, default=cfg.ORO / "tabla_temporal.parquet")
    p_ent.add_argument("--salida", type=Path, default=cfg.REPORTES / "predictor_despliegue.joblib")

    p_pred = sub.add_parser("predecir", help="Puntúa un protocolo desde JSON o Parquet")
    p_pred.add_argument("--modelo", type=Path, default=cfg.REPORTES / "predictor_despliegue.joblib")
    p_pred.add_argument("--protocolo", type=Path, required=True, help="Archivo .json o .parquet con uno o más estudios")
    p_pred.add_argument("--top-factores", type=int, default=5)

    args = parser.parse_args()
    if args.comando == "entrenar":
        df = pd.read_parquet(args.entrada)
        if "conjunto" in df.columns:
            df = df[df["conjunto"] == "entrenamiento"].reset_index(drop=True)
        pred = PredictorProtocolo().fit(df)
        pred.guardar(args.salida)
        print(
            f"Predictor guardado en {args.salida} | umbral F1={pred.umbral_clasificacion_:.4f} "
            f"| umbral Top 20 %={pred.umbral_top20_:.4f}"
        )
    else:
        pred = PredictorProtocolo.cargar(args.modelo)
        if args.protocolo.suffix.lower() == ".json":
            contenido = json.loads(args.protocolo.read_text())
            salidas = pred.predecir_protocolos(contenido, top_k_factores=args.top_factores)
        else:
            salidas = pred.predecir_protocolos(pd.read_parquet(args.protocolo), top_k_factores=args.top_factores)
        print(json.dumps([s.como_diccionario() for s in salidas], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
