"""Interpretabilidad con TreeSHAP nativo de XGBoost (sección 3.5 y tarea P3-M2).

Usa `booster.predict(dmatrix, pred_contribs=True)` directamente sobre el booster de XGBoost
(TreeSHAP exacto de Lundberg et al.), evitando la incompatibilidad de serialización
`base_score="[5E-1]"` entre `xgboost 3.2` y `shap 0.48` registrada en `docs/experiencia.md`.

Produce:
  - Importancia global por variable (`resumen_importancia_global`).
  - Desglose de contribución entre variables estructuradas y embeddings PubMedBERT
    (`resumen_por_bloque`).
  - Explicaciones locales por estudio (`explicacion_local`).
  - Gráficos listos para el artículo en `reportes/figuras/` (`graficar_importancia_global`,
    `graficar_bloques`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb


def _clasificar_bloque(nombre: str) -> str:
    if nombre.startswith("pubmedbert_pca_") or nombre.startswith("emb_"):
        return "pubmedbert"
    if nombre.startswith("tfidf_") or nombre.startswith("doc2vec_"):
        return "texto_m0"
    return "estructurada"


def calcular_shap_xgboost(
    modelo_xgb: Any,
    X: Any,
    nombres_variables: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula valores TreeSHAP exactos con `pred_contribs=True`.

    Devuelve `(valores_shap, valor_base)` donde `valores_shap` tiene forma `(n_muestras, n_vars)`
    y `valor_base` tiene forma `(n_muestras,)`.
    """
    booster = modelo_xgb.get_booster() if hasattr(modelo_xgb, "get_booster") else modelo_xgb
    dmat = xgb.DMatrix(X)
    contribs = np.asarray(booster.predict(dmat, pred_contribs=True), dtype=np.float64)
    valores_shap = contribs[:, :-1]
    valor_base = contribs[:, -1]
    if nombres_variables is not None and len(nombres_variables) != valores_shap.shape[1]:
        raise ValueError(
            f"Número de nombres ({len(nombres_variables)}) != columnas SHAP ({valores_shap.shape[1]})"
        )
    return valores_shap, valor_base


def resumen_importancia_global(
    valores_shap: np.ndarray,
    nombres_variables: Sequence[str],
    top_n: int | None = None,
) -> pd.DataFrame:
    """Tabla ordenada por importancia global `mean(|SHAP|)`."""
    abs_mean = np.abs(valores_shap).mean(axis=0)
    signed_mean = valores_shap.mean(axis=0)
    prop_pos = (valores_shap > 0).mean(axis=0)
    total = float(abs_mean.sum()) or 1.0

    df = pd.DataFrame({
        "variable": list(nombres_variables),
        "bloque": [_clasificar_bloque(n) for n in nombres_variables],
        "importancia_media_abs": abs_mean,
        "peso_relativo": abs_mean / total,
        "shap_medio": signed_mean,
        "prop_positiva": prop_pos,
    }).sort_values("importancia_media_abs", ascending=False).reset_index(drop=True)
    return df.head(top_n) if top_n is not None else df


def resumen_por_bloque(valores_shap: np.ndarray, nombres_variables: Sequence[str]) -> pd.DataFrame:
    """Agrega la importancia global por bloque (estructuradas vs PubMedBERT vs texto M0)."""
    imp = resumen_importancia_global(valores_shap, nombres_variables)
    agg = (
        imp.groupby("bloque", as_index=False)
        .agg(
            n_variables=("variable", "size"),
            importancia_total=("importancia_media_abs", "sum"),
            peso_relativo=("peso_relativo", "sum"),
        )
        .sort_values("importancia_total", ascending=False)
        .reset_index(drop=True)
    )
    return agg


def explicacion_local(
    valores_shap: np.ndarray,
    valor_base: np.ndarray,
    nombres_variables: Sequence[str],
    indice: int,
    top_k: int = 10,
) -> pd.DataFrame:
    """Devuelve los `top_k` factores impulsores de riesgo para la observación `indice`."""
    fila = valores_shap[indice]
    orden = np.argsort(-np.abs(fila))[:top_k]
    return pd.DataFrame({
        "variable": [nombres_variables[i] for i in orden],
        "bloque": [_clasificar_bloque(nombres_variables[i]) for i in orden],
        "shap": fila[orden],
        "abs_shap": np.abs(fila[orden]),
        "direccion": ["aumenta_riesgo" if v > 0 else "reduce_riesgo" for v in fila[orden]],
        "valor_base": float(valor_base[indice]),
    })


def graficar_importancia_global(
    resumen: pd.DataFrame,
    ruta_salida: Path,
    top_n: int = 20,
    titulo: str = "Importancia global TreeSHAP (M1)",
) -> Path:
    """Guarda gráfico de barras horizontales con las `top_n` variables más importantes."""
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    datos = resumen.head(top_n).iloc[::-1]
    colores = ["#1f77b4" if b == "estructurada" else "#ff7f0e" for b in datos["bloque"]]

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.32 * len(datos))))
    ax.barh(datos["variable"], datos["importancia_media_abs"], color=colores)
    ax.set_xlabel("mean(|SHAP|) en log-odds")
    ax.set_title(titulo)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=180)
    plt.close(fig)
    return ruta_salida


def graficar_bloques(
    resumen_bloques: pd.DataFrame,
    ruta_salida: Path,
    titulo: str = "Contribución global por bloque de variables (TreeSHAP)",
) -> Path:
    """Guarda gráfico comparando el peso relativo de variables estructuradas vs PubMedBERT."""
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(resumen_bloques["bloque"], 100.0 * resumen_bloques["peso_relativo"], color=["#1f77b4", "#ff7f0e", "#2ca02c"][:len(resumen_bloques)])
    ax.set_ylabel("Peso relativo (%)")
    ax.set_title(titulo)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, pct in enumerate(100.0 * resumen_bloques["peso_relativo"]):
        ax.text(i, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=180)
    plt.close(fig)
    return ruta_salida
