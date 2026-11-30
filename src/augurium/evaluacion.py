"""Diseño de la prueba (secciones 3.4.2 y 3.4.4).

- 25 particiones: validación cruzada estratificada de 5 particiones, repetida con semillas 0-4.
- Métricas por partición: AUC-ROC, AUC-PR, exactitud balanceada, F1 (clase terminado) y lift
  en el 20 % superior.
- Comparación pareada con la prueba t corregida de Nadeau y Bengio (2003).
- Análisis 3: intervalos bootstrap (1000 remuestreos) sobre el único conjunto de prueba.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from augurium import config as cfg


# Particiones
def asignar_particiones(ids: pd.Series, y: pd.Series | np.ndarray,
                        semillas: tuple[int, ...] = cfg.SEMILLAS_REPETICION,
                        n_particiones: int = cfg.N_PARTICIONES) -> pd.DataFrame:
    """Tabla (nct_id, rep_0..rep_4) con el número de partición de prueba de cada estudio.

    Guardar esta tabla en el repositorio fija las particiones antes de entrenar (registro del día 5).
    El orden de `ids` debe ser estable (p. ej., ordenado por nct_id) para que sea reproducible.
    """
    y = np.asarray(y)
    tabla = pd.DataFrame({"nct_id": np.asarray(ids)})
    for semilla in semillas:
        skf = StratifiedKFold(n_splits=n_particiones, shuffle=True, random_state=semilla)
        particion = np.empty(len(y), dtype=np.int8)
        for k, (_, prueba) in enumerate(skf.split(np.zeros(len(y)), y)):
            particion[prueba] = k
        tabla[f"rep_{semilla}"] = particion
    return tabla


def iterar_particiones(tabla: pd.DataFrame) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Genera (repeticion, particion, idx_entrenamiento, idx_prueba) en posiciones de `tabla`."""
    for col in [c for c in tabla.columns if c.startswith("rep_")]:
        rep = int(col.split("_")[1])
        valores = tabla[col].to_numpy()
        for k in np.unique(valores):
            yield rep, int(k), np.flatnonzero(valores != k), np.flatnonzero(valores == k)


# Métricas
def lift_superior(y: np.ndarray, puntaje: np.ndarray, fraccion: float = cfg.FRACCION_LIFT) -> float:
    """Proporción de positivos en el `fraccion` superior / proporción de positivos global."""
    y = np.asarray(y)
    k = max(1, int(np.ceil(fraccion * len(y))))
    orden = np.argsort(-np.asarray(puntaje), kind="stable")[:k]
    return float(y[orden].mean() / y.mean())


def umbral_max_f1(y: np.ndarray, puntaje: np.ndarray) -> float:
    """Umbral que maximiza F1 (para M1, sobre predicciones de validación internas)."""
    precision, sensibilidad, umbrales = precision_recall_curve(y, puntaje)
    f1 = 2 * precision * sensibilidad / np.clip(precision + sensibilidad, 1e-12, None)
    return float(umbrales[np.argmax(f1[:-1])])


def calcular_metricas(y: np.ndarray, puntaje: np.ndarray, umbral: float = 0.5) -> dict[str, float]:
    y = np.asarray(y)
    pred = (np.asarray(puntaje) >= umbral).astype(int)
    return {
        "auc_roc": roc_auc_score(y, puntaje),
        "auc_pr": average_precision_score(y, puntaje),
        "exactitud_balanceada": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "lift_20": lift_superior(y, puntaje),
    }


METRICAS = ("auc_roc", "auc_pr", "exactitud_balanceada", "f1", "lift_20")


# Comparación entre modelos
@dataclass
class ResultadoComparacion:
    metrica: str
    diferencia_media: float
    ic_inferior: float
    ic_superior: float
    t: float
    p_valor: float
    n: int

    @property
    def supera(self) -> bool:
        """Criterio de éxito: diferencia media positiva y el IC al 95 % no incluye el cero."""
        return self.diferencia_media > 0 and self.ic_inferior > 0


def prueba_t_corregida(diferencias: np.ndarray,
                       cociente_prueba_entrenamiento: float = cfg.COCIENTE_PRUEBA_ENTRENAMIENTO,
                       nivel: float = 0.95, metrica: str = "") -> ResultadoComparacion:
    """Prueba t corregida de Nadeau y Bengio (2003) para validación cruzada repetida.

    Var corregida = (1/J + n_prueba/n_entrenamiento) * s^2, con J = número de particiones (25).
    """
    d = np.asarray(diferencias, dtype=float)
    j = len(d)
    media = d.mean()
    var = d.var(ddof=1)
    ee = np.sqrt((1 / j + cociente_prueba_entrenamiento) * var)
    gl = j - 1
    if ee == 0:
        t, p = (np.inf if media else 0.0), (0.0 if media else 1.0)
    else:
        t = media / ee
        p = 2 * stats.t.sf(abs(t), gl)
    margen = stats.t.ppf(0.5 + nivel / 2, gl) * ee
    return ResultadoComparacion(metrica, media, media - margen, media + margen, float(t), float(p), j)


def comparar_modelos(resultados: pd.DataFrame, modelo_a: str, modelo_b: str,
                     metricas: tuple[str, ...] = METRICAS) -> pd.DataFrame:
    """Compara B - A con resultados en formato largo (modelo, repeticion, particion, <métricas>)."""
    a = resultados[resultados["modelo"] == modelo_a].set_index(["repeticion", "particion"])
    b = resultados[resultados["modelo"] == modelo_b].set_index(["repeticion", "particion"])
    comunes = a.index.intersection(b.index)
    if len(comunes) != len(a) or len(comunes) != len(b):
        raise ValueError("Los modelos no se evaluaron sobre las mismas particiones")
    filas = []
    for m in metricas:
        r = prueba_t_corregida((b.loc[comunes, m] - a.loc[comunes, m]).to_numpy(), metrica=m)
        filas.append({**r.__dict__, "supera": r.supera})
    return pd.DataFrame(filas)


def resumir(resultados: pd.DataFrame, metricas: tuple[str, ...] = METRICAS) -> pd.DataFrame:
    """Media y desviación estándar de cada métrica por modelo en las 25 particiones."""
    return resultados.groupby("modelo")[list(metricas)].agg(["mean", "std"])


# Bootstrap (Análisis 3)
def intervalo_bootstrap(y: np.ndarray, puntaje: np.ndarray,
                        funcion: Callable[[np.ndarray, np.ndarray], float],
                        n: int = cfg.N_BOOTSTRAP, nivel: float = 0.95,
                        semilla: int = cfg.SEMILLA_GLOBAL) -> tuple[float, float, float]:
    """Estimación puntual e intervalo percentil (estratificado por clase)."""
    y, puntaje = np.asarray(y), np.asarray(puntaje)
    rng = np.random.default_rng(semilla)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    valores = np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        valores[i] = funcion(y[idx], puntaje[idx])
    alfa = (1 - nivel) / 2
    return float(funcion(y, puntaje)), float(np.quantile(valores, alfa)), float(np.quantile(valores, 1 - alfa))
