"""
Comparar dos modelos en test con los mismos pares (#66: el modelo actual contra el reentrenado con
negativos difíciles). Mismas métricas que la evaluación en test (#21): IoU de locación por píxel (global,
sumando todos los pares) con intervalo bootstrap, y precisión, recall y falsas alarmas por objeto; sin y
con el filtro de objetos chicos (`linea_base.MINIMO_PX`). La diferencia entre modelos se estima con
bootstrap pareado (los mismos pares remuestreados en los dos).
"""
import numpy as np
import pandas as pd

from vmseg.linea_base import MINIMO_PX, filtrar_chicos
from vmseg.metricas import evaluar
from vmseg.recorte import LOCACION, SIN_ETIQUETA

B = 2000


def filtrar(preds, minimo=MINIMO_PX):
    """Predicciones (n, H, W) sin los objetos de locación de menos de `minimo` px."""
    return np.stack([filtrar_chicos(p == LOCACION, minimo) for p in preds]).astype(np.uint8)


def conteos_por_par(reales, preds):
    """VP, FP y FN de píxeles de locación de cada par (sin los 255). Array (n_pares, 3)."""
    validos = reales != SIN_ETIQUETA
    r = (reales == LOCACION) & validos
    p = (preds == LOCACION) & validos
    return np.stack([(r & p).sum(axis=(1, 2)), (~r & p).sum(axis=(1, 2)), (r & ~p).sum(axis=(1, 2))], axis=1)


def iou_total(c):
    vp, fp, fn = c.sum(axis=0)
    return vp / (vp + fp + fn) if vp + fp + fn else float("nan")


def ic_bootstrap(c, b=B, semilla=42):
    """IoU global y su intervalo del 95 % remuestreando pares."""
    rng = np.random.default_rng(semilla)
    n = len(c)
    m = [iou_total(c[rng.integers(0, n, n)]) for _ in range(b)]
    return iou_total(c), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dif_pareada(c_nuevo, c_actual, b=B, semilla=42):
    """IoU(nuevo) − IoU(actual) sobre los mismos pares, con su intervalo del 95 % (bootstrap pareado)."""
    assert len(c_nuevo) == len(c_actual)
    rng = np.random.default_rng(semilla)
    n = len(c_nuevo)
    difs = []
    for _ in range(b):
        idx = rng.integers(0, n, n)
        difs.append(iou_total(c_nuevo[idx]) - iou_total(c_actual[idx]))
    return iou_total(c_nuevo) - iou_total(c_actual), float(np.percentile(difs, 2.5)), float(np.percentile(difs, 97.5))


def fila_metricas(reales, preds):
    """IoU con IC, F1, VP, FP, FN, precisión y recall por objeto, y píxeles marcados en pares sin locación."""
    tabla, _ = evaluar(zip(reales, preds))
    loc = tabla.loc["locacion"]
    iou, inf, sup = ic_bootstrap(conteos_por_par(reales, preds))
    sin_loc = np.array([not (r == LOCACION).any() for r in reales])
    return dict(iou=iou, ic_inf=inf, ic_sup=sup, f1=loc["f1"], vp=int(loc["vp"]), fp=int(loc["fp"]),
                fn=int(loc["fn"]), precision=loc["precision"], recall=loc["recall"],
                px_en_pares_sin_locacion=int((preds[sin_loc] == LOCACION).sum()))


def comparar_test(resultados, nombres, splits, minimo=MINIMO_PX):
    """
    resultados: {(modelo, split): dict(ids, reales, preds)}. nombres: {modelo: nombre corto}, el primero
    es el actual y el segundo el nuevo. Devuelve (métricas por modelo/split/filtro, diferencias pareadas).
    """
    actual, nuevo = list(nombres)
    filas, difs = [], []
    for split in splits:
        assert resultados[(actual, split)]["ids"] == resultados[(nuevo, split)]["ids"], "no son los mismos pares"
        reales = resultados[(actual, split)]["reales"]
        for filtro, f in (("no", lambda p: p), (f"≥ {minimo} px", lambda p: filtrar(p, minimo))):
            preds = {m: f(resultados[(m, split)]["preds"]) for m in nombres}
            for m in nombres:
                filas.append(dict(modelo=nombres[m], split=split, filtro=filtro, pares=len(reales),
                                  **fila_metricas(reales, preds[m])))
            d, inf, sup = dif_pareada(conteos_por_par(reales, preds[nuevo]), conteos_por_par(reales, preds[actual]))
            difs.append(dict(split=split, filtro=filtro, dif_iou_nuevo_menos_actual=d, ic_inf=inf, ic_sup=sup,
                             significativa=not (inf <= 0 <= sup)))
    return pd.DataFrame(filas), pd.DataFrame(difs)
