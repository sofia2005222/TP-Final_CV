"""
Reentrenar con negativos difíciles (#65): K-fold del modelo principal sin y con los negativos
difíciles de #64, en los mismos folds, evaluando cada fold de la misma forma.

`DatasetConfig(negativos_dificiles=True)` suma los pares de indice_negativos_dificiles.csv al
entrenamiento; `asignar_folds` no los cuenta para repartir los bloques, así los folds de los 159 pares
son los mismos con y sin. Para que la comparación sea justa, cada fold se evalúa sobre:

- **val de siempre:** los pares de validación del fold sin los negativos difíciles (los mismos en las
  dos versiones): IoU de locación por píxel y precisión, recall y falsas alarmas por objeto;
- **negativos difíciles del fold:** los de los bloques de validación, que ninguna de las dos versiones
  vio al entrenar: cuántas falsas alarmas (objetos) y cuántos píxeles marca en ellos.

Las dos cosas, sin y con el filtro de objetos de menos de 50 px (`linea_base.MINIMO_PX`).
"""
import numpy as np
import pandas as pd
import torch

from vmseg.dataset_pares import K_FOLDS, ParesDataset, asignar_folds, leer_indice_entrenamiento
from vmseg.linea_base import MINIMO_PX, filtrar_chicos
from vmseg.metricas import evaluar
from vmseg.recorte import LOCACION

METRICAS = ["iou", "precision", "recall", "vp", "fp", "fn"]


def ids_validacion(data_root, fold, k=K_FOLDS):
    """(ids de val de siempre, ids de negativos difíciles en val) del fold; iguales con y sin."""
    indice = leer_indice_entrenamiento(data_root, negativos_dificiles=True)
    folds = asignar_folds(indice, k)
    dificil = indice.set_index("id")["negativo_dificil"]
    val = folds.index[folds == fold]
    return [i for i in val if not dificil[i]], [i for i in val if dificil[i]]


def predecir_ids(model, dataset_config, ids, mean, std, device="cpu"):
    """(real, pred) de cada par, normalizado con `mean` y `std` (los del entrenamiento del fold)."""
    ds = ParesDataset(dataset_config, ids=ids, mean=mean, std=std)
    model.eval()
    pares = []
    with torch.no_grad():
        for i in range(len(ds)):
            x, mask = ds[i]
            pred = model(x[None].to(device)).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            pares.append((mask.numpy(), pred))
    return pares


def metricas(pares, minimo=0):
    """IoU de locación por píxel, conteo por objeto y píxeles marcados; con `minimo`, filtra los chicos."""
    if minimo:
        pares = [(real, filtrar_chicos(pred == LOCACION, minimo)) for real, pred in pares]
    if not pares:
        return {**{m: float("nan") for m in METRICAS}, "pixeles_marcados": 0}
    tabla, _ = evaluar(pares)
    fila = tabla.loc["locacion"]
    salida = {m: (float(fila[m]) if pd.notna(fila[m]) else float("nan")) for m in METRICAS}
    salida["pixeles_marcados"] = int(sum((pred == LOCACION).sum() for _, pred in pares))
    return salida


def evaluar_fold(model, dataset_config, fold, mean, std, device="cpu", k=K_FOLDS, minimo=MINIMO_PX):
    """Métricas del fold sobre val de siempre y sobre los negativos difíciles, sin y con filtro."""
    val, dificiles = ids_validacion(dataset_config.data_root, fold, k)
    p_val = predecir_ids(model, dataset_config, val, mean, std, device)
    p_hn = predecir_ids(model, dataset_config, dificiles, mean, std, device)
    salida = dict(pares_val_base=len(val), pares_val_hn=len(dificiles))
    for sufijo, m in (("", 0), (f"_f{minimo}", minimo)):
        for nombre, pares in (("val", p_val), ("hn", p_hn)):
            for clave, valor in metricas(pares, m).items():
                salida[f"{nombre}_{clave}{sufijo}"] = valor
    return salida


COMPARAR = [
    ("val_iou", "IoU de locación (val de siempre)"),
    ("val_precision", "precisión por objeto (val de siempre)"),
    ("val_recall", "recall por objeto (val de siempre)"),
    ("val_fp", "falsas alarmas (val de siempre)"),
    ("hn_fp", "falsas alarmas en los negativos difíciles de val"),
    ("hn_pixeles_marcados", "píxeles marcados en los negativos difíciles de val"),
]


def comparar(sin, con, minimo=MINIMO_PX):
    """
    Tabla sin/con negativos difíciles: media ± desvío entre folds (los conteos, sumados) de cada métrica,
    sin y con el filtro de `minimo` px. `sin`, `con`: listas de resúmenes por fold (de `evaluar_fold`).
    """
    filas = []
    for sufijo, filtro in (("", "no"), (f"_f{minimo}", f"≥ {minimo} px")):
        for clave, nombre in COMPARAR:
            fila = dict(metrica=nombre, filtro=filtro)
            for version, res in (("sin", sin), ("con", con)):
                v = np.array([r[clave + sufijo] for r in res], dtype=float)
                if clave.endswith(("_fp", "pixeles_marcados")):
                    fila[version] = f"{int(np.nansum(v))}"
                else:
                    fila[version] = f"{np.nanmean(v):.3f} ± {np.nanstd(v, ddof=1):.3f}" if len(v) > 1 \
                        else f"{np.nanmean(v):.3f}"
            filas.append(fila)
    return pd.DataFrame(filas)
