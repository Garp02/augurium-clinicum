"""Representaciones de texto y embeddings de PubMedBERT (secciones 3.3.3 y 3.4.3).

Regla contra fuga de información (docs/diseno_prueba.md):
  - Los embeddings crudos de PubMedBERT (modelo preentrenado congelado) dependen únicamente
    del texto de cada estudio y pueden precomputarse y guardarse en `data/oro/`.
  - Todo ajuste dependiente de datos (TF-IDF, SVD, PCA a 100 componentes sobre embeddings)
    se encapsula en transformadores compatibles con scikit-learn para ajustarse dentro de
    cada partición de entrenamiento.

Uso:
    python -m augurium.texto --tabla tabla_replicacion
    python -m augurium.texto --tabla tabla_temporal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from augurium import config as cfg

MODELO_PUBMEDBERT = "NeuML/pubmedbert-base-embeddings"
N_COMPONENTES_PCA_BERT = 100

COLUMNAS_TEXTO_DEFECTO = (
    "texto_titulo_breve",
    "texto_resumen_breve",
    "texto_descripcion_detallada",
    "texto_palabras_clave",
    "texto_criterios",
)


def concatenar_textos(df: pd.DataFrame, columnas: tuple[str, ...] = COLUMNAS_TEXTO_DEFECTO) -> pd.Series:
    """Combina las columnas de texto disponibles de un estudio en una sola cadena."""
    presentes = [c for c in columnas if c in df.columns]
    if not presentes:
        return pd.Series([""] * len(df), index=df.index, dtype="string")
    partes = [df[c].astype("string").fillna("").str.strip() for c in presentes]
    combinado = partes[0]
    for p in partes[1:]:
        combinado = combinado.str.cat(p, sep="\n")
    return combinado.str.replace(r"\n{2,}", "\n", regex=True).str.strip().astype("string")


def construir_transformador_tfidf(
    max_features: int = 300,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 5,
) -> TfidfVectorizer:
    """Vectorizador TF-IDF para ajustarse exclusivamente dentro de cada fold de entrenamiento."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )


class ProyectorEmbeddingsPCA(BaseEstimator, TransformerMixin):
    """Estandariza y proyecta embeddings precomputados a `n_componentes` dentro de cada fold."""

    def __init__(self, n_componentes: int = N_COMPONENTES_PCA_BERT, semilla: int = cfg.SEMILLA_GLOBAL):
        self.n_componentes = n_componentes
        self.semilla = semilla

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> ProyectorEmbeddingsPCA:
        X = np.asarray(X, dtype=np.float32)
        k = min(self.n_componentes, X.shape[0], X.shape[1])
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X)
        self.pca_ = PCA(n_components=k, random_state=self.semilla)
        self.pca_.fit(Xs)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(np.asarray(X, dtype=np.float32))
        return self.pca_.transform(Xs).astype(np.float32)


def extraer_embeddings_pubmedbert(
    df: pd.DataFrame,
    modelo: str = MODELO_PUBMEDBERT,
    columnas: tuple[str, ...] = COLUMNAS_TEXTO_DEFECTO,
    batch_size: int = 64,
    device: str | None = None,
) -> pd.DataFrame:
    """Genera embeddings crudos de PubMedBERT (1 renglón por `nct_id`)."""
    import torch
    from sentence_transformers import SentenceTransformer

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    textos = concatenar_textos(df, columnas=columnas).tolist()
    encoder = SentenceTransformer(modelo, device=device)
    matriz = encoder.encode(
        textos,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    cols_emb = [f"emb_{i:03d}" for i in range(matriz.shape[1])]
    salida = pd.DataFrame(matriz, columns=cols_emb)
    salida.insert(0, "nct_id", df["nct_id"].to_numpy())
    return salida


def ruta_embeddings(nombre_tabla: str) -> Path:
    return cfg.ORO / f"embeddings_pubmedbert_{nombre_tabla}.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tabla", choices=("tabla_replicacion", "tabla_temporal"), default="tabla_replicacion")
    parser.add_argument("--modelo", default=MODELO_PUBMEDBERT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    df = pd.read_parquet(cfg.ORO / f"{args.tabla}.parquet")
    emb = extraer_embeddings_pubmedbert(df, modelo=args.modelo, batch_size=args.batch_size, device=args.device)
    destino = ruta_embeddings(args.tabla)
    emb.to_parquet(destino, index=False)
    print(f"Guardado {destino.name}: {emb.shape[0]:,} estudios x {emb.shape[1] - 1} dims")


if __name__ == "__main__":
    main()
