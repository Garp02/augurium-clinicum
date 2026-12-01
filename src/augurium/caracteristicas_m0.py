"""Construcción de las ~640 variables del modelo de referencia M0 (Elkin y Zhu, 2021).

Combina tres bloques ajustados estrictamente dentro del conjunto de entrenamiento de cada
partición (sin fuga entre entrenamiento y prueba, `docs/diseno_prueba.md`):
  1. Variables estructuradas de administración, diseño, elegibilidad, patrocinio, sitios,
     intervenciones, desenlaces y condiciones MeSH:
       - Numéricas: imputación por mediana (opcional) y estandarización media 0 / varianza 1.
       - Categóricas y banderas ternarias: codificación one-hot (`handle_unknown="ignore"`).
  2. Representación léxica **TF-IDF** sobre palabras clave (`texto_palabras_clave`) y resumen
     breve (`texto_resumen_breve`), seleccionando los términos de mayor peso en entrenamiento.
  3. Representación semántica **Doc2Vec** (`gensim`) entrenada únicamente sobre las
     descripciones detalladas y criterios de elegibilidad del conjunto de entrenamiento.

Por omisión, cuando `dim_total_objetivo=640`, el número máximo de términos TF-IDF se ajusta
automáticamente a `640 - n_estructuradas - dim_doc2vec`, produciendo exactamente 640 columnas
sobre cohortes reales (y adaptándose sin error en corpus sintéticos pequeños).

Las variables adicionales diseñadas en `oro.py` para el modelo propuesto (complejidad de
criterios, retraso de registro, duración planeada, densidad por sitio, etc.) se listan por
separado en `COLUMNAS_ADICIONALES_M1` para preservar limpia la escalera de ablación A1 -> A2.
"""

from __future__ import annotations

import re
from typing import Sequence
import zlib

from gensim.models.doc2vec import Doc2Vec, TaggedDocument
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from augurium import config as cfg

DIM_OBJETIVO_M0 = 640
DIM_DOC2VEC_DEFECTO = 200
DIM_TFIDF_DEFECTO = 300

# Bloques tabulares base del método de referencia (Elkin y Zhu, 2021)
COLUMNAS_NUMERICAS_M0: tuple[str, ...] = (
    "enrollment",
    "number_of_arms",
    "number_of_groups",
    "minimum_age",
    "maximum_age",
    "n_sitios",
    "n_paises",
    "n_colaboradores",
    "n_intervenciones",
    "n_interv_drug",
    "n_interv_biological",
    "n_interv_device",
    "n_interv_behavioral",
    "n_interv_procedure",
    "n_interv_dietary_supplement",
    "n_interv_radiation",
    "n_interv_diagnostic_test",
    "n_interv_other",
    "n_grupos_diseno",
    "n_desenlaces_total",
    "n_desenlaces_primarios",
    "n_desenlaces_secundarios",
    "n_desenlaces_otros",
    "n_condiciones_mesh",
    "n_condiciones_mesh_list",
    "n_condiciones_mesh_ancestor",
    "n_oficiales",
    "n_palabras_clave",
)

COLUMNAS_CATEGORICAS_M0: tuple[str, ...] = (
    "pais_principal",
    "study_type",
    "phase",
    "enrollment_type",
    "plan_to_share_ipd",
    "source_class",
    "gender",
    "sampling_method",
    "allocation",
    "intervention_model",
    "observational_model",
    "primary_purpose",
    "time_perspective",
    "masking",
    "responsible_party_type",
    "patrocinador_principal_clase",
    "has_dmc",
    "has_expanded_access",
    "is_fda_regulated_drug",
    "is_fda_regulated_device",
    "healthy_volunteers",
    "adult",
    "child",
    "older_adult",
    "subject_masked",
    "caregiver_masked",
    "investigator_masked",
    "outcomes_assessor_masked",
    "tiene_sitio_eeuu",
    "tiene_colaboradores",
    "tiene_placebo",
    "tiene_comparador_activo",
    "tiene_grupo_experimental",
)

# Variables derivadas propias de la propuesta (se incorporan en el escalón A2 de M1)
COLUMNAS_ADICIONALES_M1: tuple[str, ...] = (
    "anio_inicio",
    "mes_inicio",
    "retraso_registro_dias",
    "duracion_planeada_dias",
    "rango_edad",
    "es_multicentrico",
    "es_multinacional",
    "enrollment_por_sitio",
    "n_enmascarados",
    "longitud_resumen_breve",
    "longitud_descripcion_detallada",
    "longitud_criterios",
    "n_criterios_inclusion",
    "n_criterios_exclusion",
    "n_investigadores_principales",
    "n_directores_estudio",
    "es_patrocinio_industria",
    "es_patrocinio_nih",
    "n_paises_facilities",
    "n_tipos_intervencion",
)

COLUMNAS_NO_PREDICTORAS: frozenset[str] = frozenset({
    "nct_id",
    "terminado",
    "bajo_reclutamiento",
    "conjunto",
    "why_stopped",
    "start_date",
    "completion_date",
    "study_first_submitted_date",
})

_PATRON_TOKENS = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]{1,}")


def _tokenizar(texto: str) -> list[str]:
    return _PATRON_TOKENS.findall(texto.lower())


def _combinar_textos(df: pd.DataFrame, columnas: Sequence[str]) -> list[str]:
    presentes = [c for c in columnas if c in df.columns]
    if not presentes:
        return [""] * len(df)
    partes = [df[c].astype("string").fillna("") for c in presentes]
    combinado = partes[0]
    for serie in partes[1:]:
        combinado = combinado + " " + serie
    return combinado.str.strip().tolist()


class PreprocesadorM0(BaseEstimator, TransformerMixin):
    """Transformador scikit-learn que construye la representación de M0 sin fuga entre folds.

    Parámetros
    ----------
    dim_total_objetivo:
        Número total deseado de columnas (640 en Elkin y Zhu, 2021). Si es `None`, usa
        directamente `max_tfidf` como tope del bloque TF-IDF.
    dim_doc2vec:
        Dimensión de los vectores Doc2Vec sobre textos descriptivos (0 para desactivar).
    max_tfidf:
        Tope de términos TF-IDF cuando `dim_total_objetivo` es `None`.
    libre_de_fuga:
        Si `True` (Análisis 3), excluye estrictamente cualquier columna en
        `cfg.COLUMNAS_FUGA_TEMPORAL` aunque esté presente en el DataFrame de entrada.
    imputar_numericas:
        Si `True`, imputa faltantes numéricos con la mediana del conjunto de entrenamiento.
    escalar_numericas:
        Si `True`, estandariza las columnas numéricas con media y desviación de entrenamiento.
    epocas_doc2vec:
        Número de épocas de entrenamiento para Doc2Vec.
    min_count_doc2vec:
        Frecuencia mínima de palabra en Doc2Vec.
    semilla:
        Semilla para reproducibilidad determinista de Doc2Vec (`workers=1`).
    """

    def __init__(
        self,
        dim_total_objetivo: int | None = DIM_OBJETIVO_M0,
        dim_doc2vec: int = DIM_DOC2VEC_DEFECTO,
        max_tfidf: int = DIM_TFIDF_DEFECTO,
        libre_de_fuga: bool = False,
        imputar_numericas: bool = True,
        escalar_numericas: bool = True,
        epocas_doc2vec: int = 10,
        min_count_doc2vec: int = 2,
        pasos_inferencia_doc2vec: int = 10,
        columnas_tfidf: tuple[str, ...] = ("texto_palabras_clave", "texto_resumen_breve"),
        columnas_doc2vec: tuple[str, ...] = ("texto_descripcion_detallada", "texto_criterios"),
        semilla: int = cfg.SEMILLA_GLOBAL,
    ) -> None:
        self.dim_total_objetivo = dim_total_objetivo
        self.dim_doc2vec = dim_doc2vec
        self.max_tfidf = max_tfidf
        self.libre_de_fuga = libre_de_fuga
        self.imputar_numericas = imputar_numericas
        self.escalar_numericas = escalar_numericas
        self.epocas_doc2vec = epocas_doc2vec
        self.min_count_doc2vec = min_count_doc2vec
        self.pasos_inferencia_doc2vec = pasos_inferencia_doc2vec
        self.columnas_tfidf = columnas_tfidf
        self.columnas_doc2vec = columnas_doc2vec
        self.semilla = semilla

    def _seleccionar_columnas_base(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        prohibidas = set(COLUMNAS_NO_PREDICTORAS)
        if self.libre_de_fuga:
            prohibidas |= set(cfg.COLUMNAS_FUGA_TEMPORAL)

        cols_num = [c for c in COLUMNAS_NUMERICAS_M0 if c in df.columns and c not in prohibidas]
        cols_cat = [c for c in COLUMNAS_CATEGORICAS_M0 if c in df.columns and c not in prohibidas]
        return cols_num, cols_cat

    def _preparar_numericas(self, df: pd.DataFrame) -> np.ndarray:
        if not self.cols_num_:
            return np.empty((len(df), 0), dtype=np.float32)
        mat = np.column_stack([
            pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            for c in self.cols_num_
        ])
        return mat

    def _preparar_categoricas(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.cols_cat_:
            return pd.DataFrame(index=df.index)
        datos = {}
        for c in self.cols_cat_:
            s = df[c]
            if pd.api.types.is_bool_dtype(s.dtype):
                s = s.astype("boolean").map({True: "TRUE", False: "FALSE"})
            datos[c] = s.astype("string").fillna(cfg.CATEGORIA_FALTANTE).astype(object)
        return pd.DataFrame(datos, index=df.index)

    def fit(self, X: pd.DataFrame, y: object = None) -> PreprocesadorM0:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PreprocesadorM0 requiere un pandas.DataFrame como entrada.")

        self.cols_num_, self.cols_cat_ = self._seleccionar_columnas_base(X)
        if self.libre_de_fuga:
            fuga = (set(self.cols_num_) | set(self.cols_cat_)) & set(cfg.COLUMNAS_FUGA_TEMPORAL)
            if fuga:
                raise AssertionError(f"Se detectaron columnas con fuga temporal en M0: {sorted(fuga)}")

        # 1. Bloque numérico
        mat_num = self._preparar_numericas(X)
        self.imputador_num_: SimpleImputer | None = None
        self.escalador_num_: StandardScaler | None = None
        if self.cols_num_:
            if self.imputar_numericas:
                self.imputador_num_ = SimpleImputer(strategy="median", keep_empty_features=True)
                mat_num = self.imputador_num_.fit_transform(mat_num)
            if self.escalar_numericas:
                self.escalador_num_ = StandardScaler()
                self.escalador_num_.fit(mat_num)

        # 2. Bloque categórico one-hot
        self.codificador_cat_: OneHotEncoder | None = None
        nombres_cat: list[str] = []
        if self.cols_cat_:
            df_cat = self._preparar_categoricas(X)
            self.codificador_cat_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
            self.codificador_cat_.fit(df_cat)
            nombres_cat = [f"cat__{n}" for n in self.codificador_cat_.get_feature_names_out(self.cols_cat_)]

        n_estructuradas = len(self.cols_num_) + len(nombres_cat)
        dim_d2v = max(0, int(self.dim_doc2vec)) if any(c in X.columns for c in self.columnas_doc2vec) else 0
        self.dim_doc2vec_efectiva_ = dim_d2v

        # 3. Bloque TF-IDF (ajustado para completar dim_total_objetivo=640 si aplica)
        tiene_cols_tfidf = any(c in X.columns for c in self.columnas_tfidf)
        if self.dim_total_objetivo is not None:
            cupo_tfidf = max(0, int(self.dim_total_objetivo) - n_estructuradas - dim_d2v)
        else:
            cupo_tfidf = max(0, int(self.max_tfidf))

        self.vectorizador_tfidf_: TfidfVectorizer | None = None
        nombres_tfidf: list[str] = []
        if tiene_cols_tfidf and cupo_tfidf > 0:
            textos_tfidf = _combinar_textos(X, self.columnas_tfidf)
            if any(t.strip() for t in textos_tfidf):
                vec = TfidfVectorizer(
                    max_features=cupo_tfidf,
                    stop_words="english",
                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_+-]{1,}\b",
                    dtype=np.float32,
                    sublinear_tf=True,
                )
                try:
                    vec.fit(textos_tfidf)
                    self.vectorizador_tfidf_ = vec
                    nombres_tfidf = [f"tfidf__{t}" for t in vec.get_feature_names_out()]
                except ValueError:
                    # Vocabulario vacío (p. ej. textos en blanco en un caso extremo)
                    self.vectorizador_tfidf_ = None

        # 4. Bloque Doc2Vec entrenado exclusivamente en entrenamiento
        self.modelo_doc2vec_: Doc2Vec | None = None
        nombres_d2v: list[str] = []
        if dim_d2v > 0:
            textos_d2v = _combinar_textos(X, self.columnas_doc2vec)
            docs = [TaggedDocument(words=_tokenizar(t), tags=[i]) for i, t in enumerate(textos_d2v)]
            tiene_tokens = any(len(d.words) >= self.min_count_doc2vec or len(d.words) > 0 for d in docs)
            d2v = Doc2Vec(
                vector_size=dim_d2v,
                min_count=self.min_count_doc2vec,
                epochs=self.epocas_doc2vec,
                dm=1,
                window=5,
                workers=1,
                seed=self.semilla,
            )
            if tiene_tokens:
                d2v.build_vocab(docs)
                if len(d2v.wv) == 0 and self.min_count_doc2vec > 1:
                    d2v = Doc2Vec(
                        vector_size=dim_d2v,
                        min_count=1,
                        epochs=self.epocas_doc2vec,
                        dm=1,
                        window=5,
                        workers=1,
                        seed=self.semilla,
                    )
                    d2v.build_vocab(docs)
                if len(d2v.wv) > 0:
                    d2v.train(docs, total_examples=d2v.corpus_count, epochs=d2v.epochs)
                    self.modelo_doc2vec_ = d2v
            nombres_d2v = [f"d2v__{i:03d}" for i in range(dim_d2v)]

        nombres_num = [f"num__{c}" for c in self.cols_num_]
        self.feature_names_out_ = np.asarray([*nombres_num, *nombres_cat, *nombres_tfidf, *nombres_d2v], dtype=object)
        return self

    def _inferir_doc2vec(self, textos: list[str]) -> np.ndarray:
        dim = self.dim_doc2vec_efectiva_
        if dim == 0:
            return np.empty((len(textos), 0), dtype=np.float32)
        if self.modelo_doc2vec_ is None:
            return np.zeros((len(textos), dim), dtype=np.float32)
        vectores = np.empty((len(textos), dim), dtype=np.float32)
        for i, txt in enumerate(textos):
            # Semilla derivada del contenido textual para invariancia al orden/tamaño de lote
            semilla_doc = (int(self.semilla) + zlib.crc32(txt.encode("utf-8"))) & 0xFFFFFFFF
            self.modelo_doc2vec_.random.seed(semilla_doc)
            vectores[i] = self.modelo_doc2vec_.infer_vector(
                _tokenizar(txt), epochs=self.pasos_inferencia_doc2vec
            )
        return vectores

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("PreprocesadorM0 debe ajustarse con `fit` antes de llamar `transform`.")

        bloques: list[np.ndarray] = []

        # 1. Numéricas
        if self.cols_num_:
            mat_num = self._preparar_numericas(X)
            if self.imputador_num_ is not None:
                mat_num = self.imputador_num_.transform(mat_num)
            if self.escalador_num_ is not None:
                mat_num = self.escalador_num_.transform(mat_num)
            bloques.append(mat_num.astype(np.float32))

        # 2. Categóricas
        if self.codificador_cat_ is not None:
            df_cat = self._preparar_categoricas(X)
            bloques.append(self.codificador_cat_.transform(df_cat).astype(np.float32))

        # 3. TF-IDF
        if self.vectorizador_tfidf_ is not None:
            textos_tfidf = _combinar_textos(X, self.columnas_tfidf)
            bloques.append(self.vectorizador_tfidf_.transform(textos_tfidf).toarray().astype(np.float32))

        # 4. Doc2Vec
        if self.dim_doc2vec_efectiva_ > 0:
            textos_d2v = _combinar_textos(X, self.columnas_doc2vec)
            bloques.append(self._inferir_doc2vec(textos_d2v))

        if not bloques:
            return np.empty((len(X), 0), dtype=np.float32)
        salida = np.hstack(bloques).astype(np.float32, copy=False)
        if not self.imputar_numericas:
            return salida
        if np.isnan(salida).any():
            raise AssertionError("La matriz transformada de M0 contiene valores NaN tras imputación.")
        return salida

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return self.feature_names_out_.copy()
