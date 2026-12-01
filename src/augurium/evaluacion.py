"""Diseño de la prueba (secciones 3.4.2 y 3.4.4).

- 25 particiones: validación cruzada estratificada de 5 particiones, repetida con semillas 0-4.
- Métricas por partición: AUC-ROC, AUC-PR, exactitud balanceada, F1 (clase terminado) y lift
  en el 20 % superior.
- Comparación pareada con la prueba t corregida de Nadeau y Bengio (2003).
- Análisis 3: intervalos bootstrap (1000 remuestreos) sobre el único conjunto de prueba.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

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


def resumir_tabla_plana(resultados: pd.DataFrame, metricas: tuple[str, ...] = METRICAS) -> pd.DataFrame:
    """Tabla resumen con columnas planas `<metrica>_media` y `<metrica>_de` para exportar a CSV."""
    agrupado = resultados.groupby("modelo", sort=False)[list(metricas)].agg(["mean", "std"])
    agrupado.columns = [f"{m}_{'media' if est == 'mean' else 'de'}" for m, est in agrupado.columns]
    return agrupado.round(4).reset_index()


def comparar_contra_referencia_publicada(
    resultados: pd.DataFrame,
    valores_referencia: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Contrasta cada modelo contra los valores publicados de Elkin y Zhu (2021)."""
    ref = valores_referencia or {
        "auc_roc": cfg.REF_AUC_ROC,
        "exactitud_balanceada": cfg.REF_EXACTITUD_BALANCEADA,
        "f1": cfg.REF_F1,
    }
    filas = []
    for modelo, sub in resultados.groupby("modelo", sort=False):
        for metrica, val_ref in ref.items():
            if metrica not in sub.columns:
                continue
            dif = sub[metrica].to_numpy(dtype=float) - float(val_ref)
            r = prueba_t_corregida(dif, metrica=metrica)
            filas.append({
                "modelo": modelo,
                "metrica": metrica,
                "media_modelo": round(float(sub[metrica].mean()), 4),
                "valor_referencia": float(val_ref),
                "diferencia_media": round(r.diferencia_media, 4),
                "ic_inferior": round(r.ic_inferior, 4),
                "ic_superior": round(r.ic_superior, 4),
                "t": round(r.t, 4),
                "p_valor": round(r.p_valor, 6),
                "supera_referencia": r.supera,
            })
    return pd.DataFrame(filas)


def generar_reporte_comparativo(
    resultados: pd.DataFrame,
    modelo_propuesto: str | None = None,
    modelos_base: Sequence[str] | None = None,
    escalera_ablacion: Sequence[tuple[str, str]] = (("A0", "A1"), ("A1", "A2"), ("A2", "A3")),
    metricas: tuple[str, ...] = METRICAS,
    dir_salida: Path | None = None,
    prefijo: str = "analisis1",
) -> dict[str, pd.DataFrame]:
    """Genera resumen, comparaciones pareadas Nadeau-Bengio, ablación y contraste con referencia."""
    modelos_presentes = list(resultados["modelo"].drop_duplicates())
    propuesto = modelo_propuesto
    if propuesto is None:
        for candidato in ("M1", "A3"):
            if candidato in modelos_presentes:
                propuesto = candidato
                break

    if modelos_base is None:
        bases = [m for m in modelos_presentes if m.startswith("M0") and m != propuesto]
    else:
        bases = [m for m in modelos_base if m in modelos_presentes and m != propuesto]

    salidas: dict[str, pd.DataFrame] = {
        "resumen": resumir_tabla_plana(resultados, metricas=metricas),
        "contraste_referencia": comparar_contra_referencia_publicada(resultados),
    }

    # Comparación directa: propuesto frente a cada variante de M0 (y mejor M0 por AUC-ROC medio)
    comparaciones = []
    if propuesto and propuesto in modelos_presentes and bases:
        for base in bases:
            comp = comparar_modelos(resultados, base, propuesto, metricas=metricas)
            comp.insert(0, "modelo_propuesto", propuesto)
            comp.insert(0, "modelo_base", base)
            comparaciones.append(comp)
    salidas["comparacion_m0_vs_m1"] = (
        pd.concat(comparaciones, ignore_index=True) if comparaciones else pd.DataFrame()
    )

    # Escalera de ablación incremental (A0 -> A1 -> A2 -> A3)
    pasos_abl = []
    for anterior, siguiente in escalera_ablacion:
        alt_sig = propuesto if (siguiente == "A3" and "A3" not in modelos_presentes and propuesto == "M1") else siguiente
        if anterior in modelos_presentes and alt_sig and alt_sig in modelos_presentes:
            c_ab = comparar_modelos(resultados, anterior, alt_sig, metricas=metricas)
            c_ab.insert(0, "paso_ablacion", f"{anterior} -> {alt_sig}")
            pasos_abl.append(c_ab)
    salidas["ablacion"] = pd.concat(pasos_abl, ignore_index=True) if pasos_abl else pd.DataFrame()

    if dir_salida is not None:
        dir_salida.mkdir(parents=True, exist_ok=True)
        for clave, df_out in salidas.items():
            if not df_out.empty:
                df_out.to_csv(dir_salida / f"{clave}_{prefijo}.csv", index=False)

    return salidas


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


def diferencia_bootstrap_pareada(
    y: np.ndarray,
    puntaje_a: np.ndarray,
    puntaje_b: np.ndarray,
    funcion_a: Callable[[np.ndarray, np.ndarray], float],
    funcion_b: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n: int = cfg.N_BOOTSTRAP,
    nivel: float = 0.95,
    semilla: int = cfg.SEMILLA_GLOBAL,
) -> dict[str, float]:
    """Diferencia B - A con bootstrap pareado (los dos modelos sobre los mismos remuestreos).

    El remuestreo es estratificado por clase, como en `intervalo_bootstrap`. `funcion_b` permite
    que cada modelo use su propio umbral; por omisión es igual a `funcion_a`. `p_bilateral` es el
    doble de la fracción de remuestreos en que la diferencia cambia de signo respecto a la
    estimación puntual (con un mínimo de 1/n).
    """
    y = np.asarray(y)
    puntaje_a, puntaje_b = np.asarray(puntaje_a), np.asarray(puntaje_b)
    funcion_b = funcion_b or funcion_a
    rng = np.random.default_rng(semilla)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    difs = np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        difs[i] = funcion_b(y[idx], puntaje_b[idx]) - funcion_a(y[idx], puntaje_a[idx])
    estimacion = float(funcion_b(y, puntaje_b) - funcion_a(y, puntaje_a))
    alfa = (1 - nivel) / 2
    cambia_signo = np.mean(difs <= 0) if estimacion > 0 else np.mean(difs >= 0)
    return {
        "diferencia": estimacion,
        "ic_inferior": float(np.quantile(difs, alfa)),
        "ic_superior": float(np.quantile(difs, 1 - alfa)),
        "p_bilateral": float(min(1.0, max(2 * cambia_signo, 1 / n))),
    }


def correccion_holm(p_valores: Sequence[float]) -> np.ndarray:
    """Valores p ajustados por el método secuencial de Holm (1979), en el orden de entrada."""
    p = np.asarray(p_valores, dtype=float)
    m = len(p)
    orden = np.argsort(p)
    ajustados_ordenados = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[orden]))
    ajustados = np.empty(m)
    ajustados[orden] = ajustados_ordenados
    return ajustados


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archivos_resultados", nargs="+", type=Path, help="Uno o más CSVs con resultados por partición")
    parser.add_argument("--prefijo", default="analisis1", help="Sufijo de los archivos de salida en reportes/")
    parser.add_argument("--modelo-propuesto", default=None, help="Nombre del modelo propuesto (por omisión: M1 o A3)")
    args = parser.parse_args()

    tablas = [pd.read_csv(ruta) for ruta in args.archivos_resultados]
    combinado = pd.concat(tablas, ignore_index=True).drop_duplicates(subset=["modelo", "repeticion", "particion"])
    salidas = generar_reporte_comparativo(
        combinado,
        modelo_propuesto=args.modelo_propuesto,
        dir_salida=cfg.REPORTES,
        prefijo=args.prefijo,
    )
    for nombre, df_s in salidas.items():
        if not df_s.empty:
            print(f"[{args.prefijo}] {nombre}: {len(df_s)} renglones -> {cfg.REPORTES / f'{nombre}_{args.prefijo}.csv'}")


if __name__ == "__main__":
    main()
