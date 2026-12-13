"""
Línea de base sin aprendizaje con reglas multiespectrales (src/vmseg/linea_base.py), comparada con la red.

    python scripts/linea_base_indices.py

Necesita los pares en data/pares/ (`python -m vmseg.generar_pares bajar`) y el modelo final en
runs/modelos_finales/modelo1_siamesa_6b_finetuning/. Escribe en resultados/linea_base/:

- kfold.csv: IoU de cada fold con los mismos folds que los seis modelos; los umbrales se eligen con los
  otros cuatro folds.
- test.csv: umbrales elegidos con todo train + val y evaluados una sola vez en los dos test, junto a
  la siamesa con y sin el filtro de 50 px.
- bootstrap.csv: IoU de la siamesa menos el de la línea de base, con bootstrap pareado sobre los pares.
- ablacion.csv: la mejor combinación (elegida en train + val) sacando una regla por vez.
- umbrales.csv: los umbrales elegidos en cada caso.
"""
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import rasterio
import torch

from vmseg.config import DatasetConfig
from vmseg.dataset_pares import ParesDataset, asignar_folds
from vmseg.linea_base import (MINIMO_PX, Reglas, elegir, filtrar_chicos, interseccion_union, predecir,
                              variables)
from vmseg.metricas import evaluar
from vmseg.par import leer_indice_pares
from vmseg.recorte import LOCACION, PILETA, SIN_ETIQUETA
from vmseg.siamesa import crear_modelo, nombres_canales

PARES = "data/pares"
DIR_MODELO = "runs/modelos_finales/modelo1_siamesa_6b_finetuning"
SALIDA = "resultados/linea_base"
SPLITS_TEST = ["test_anelo", "test_externo"]
B_BOOTSTRAP = 2000

# grilla de umbrales: None desactiva la regla
GRILLA = dict(
    brillo=[None, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12],
    ndvi=[None, 0.01, 0.02, 0.03, 0.05, 0.07],
    bsi=[None, ("<", 0.0), ("<", 0.02), ("<", 0.04), (">", 0.0), (">", 0.02)],
    ndsi=[None, 0.0, 0.2, 0.4],
    ndwi=[None, 0.0, 0.2],
    morfologia=[True, False],
)
COMBINACIONES = [Reglas(b, n, s, sn, w, m) for b in GRILLA["brillo"] for n in GRILLA["ndvi"]
                 for s in GRILLA["bsi"] for sn in GRILLA["ndsi"] for w in GRILLA["ndwi"] for m in GRILLA["morfologia"]]
# la línea de base anterior (resultados/errores/errores.md): solo brillo, sin morfología, con el filtro de 50 px
SOLO_BRILLO = [i for i, r in enumerate(COMBINACIONES)
               if r.ndvi is None and r.bsi is None and r.ndsi is None and r.ndwi is None and not r.morfologia]
ABLACIONES = {
    "todas las reglas": lambda r: True,
    "sin brillo": lambda r: r.brillo is None,
    "sin NDVI": lambda r: r.ndvi is None,
    "sin BSI": lambda r: r.bsi is None,
    "sin filtro de nieve (NDSI)": lambda r: r.ndsi is None,
    "sin filtro de agua (NDWI)": lambda r: r.ndwi is None,
    "sin morfología": lambda r: not r.morfologia,
    "solo brillo (línea de base anterior)": lambda r: r.ndvi is None and r.bsi is None and r.ndsi is None
                                                      and r.ndwi is None and not r.morfologia,
}


def leer(pid):
    """T1, T2 (reflectancia) y la máscara real con la pileta como locación."""
    t1 = rasterio.open(f"{PARES}/{pid}_t1.tif").read()
    t2 = rasterio.open(f"{PARES}/{pid}_t2.tif").read()
    real = rasterio.open(f"{PARES}/{pid}_mask.tif").read(1)
    return t1, t2, np.where(real == PILETA, LOCACION, real)


def recorrer_grilla(pid):
    """Intersección y unión de locación de un par para cada combinación de la grilla."""
    t1, t2, real = leer(pid)
    v = variables(t1, t2)
    return np.array([interseccion_union(real, predecir(v, r)) for r in COMBINACIONES])


def prediccion(pid, reglas):
    t1, t2, real = leer(pid)
    return real, predecir(variables(t1, t2), reglas)


def metricas(pares):
    loc = evaluar(pares)[0].loc["locacion"]
    return dict(iou_pixel=loc["iou"], vp=int(loc["vp"]), fp=int(loc["fp"]), fn=int(loc["fn"]),
                precision_obj=loc["precision"], recall_obj=loc["recall"])


def predecir_siamesa(ids):
    """Predicción del modelo final (umbral 0,5) para cada par, como en resultados/test/."""
    info = json.load(open(f"{DIR_MODELO}/final.json"))
    config = DatasetConfig(data_root=PARES, bandas=tuple(info["bandas"]), indices=info["indices"],
                           num_classes=info["num_classes"])
    model = crear_modelo(info["arquitectura"], nombres_canales(config), num_classes=info["num_classes"],
                         modo=info["modo"])
    model.load_state_dict(torch.load(f"{DIR_MODELO}/final.pt", map_location="cpu"))
    model.eval()
    ds = ParesDataset(config, ids=ids, mean=torch.tensor(info["mean"]), std=torch.tensor(info["std"]))
    preds = {}
    with torch.no_grad():
        for i, pid in enumerate(ids):
            x, real = ds[i]
            prob = torch.softmax(model(x[None])[0], dim=0)[LOCACION].numpy()
            real = real.numpy()
            preds[pid] = np.where(real == SIN_ETIQUETA, 0, (prob > 0.5).astype(np.uint8))
    return preds


def bootstrap_pareado(iu_a, iu_b, rng):
    """IC 95 % de IoU(a) − IoU(b), remuestreando pares. iu_*: arrays (pares, 2) con intersección y unión."""
    n = len(iu_a)
    difs = []
    for _ in range(B_BOOTSTRAP):
        m = rng.integers(0, n, n)
        a, b = iu_a[m].sum(0), iu_b[m].sum(0)
        difs.append(a[0] / a[1] - b[0] / b[1])
    return np.percentile(difs, [2.5, 97.5])


def main():
    os.makedirs(SALIDA, exist_ok=True)
    indice = leer_indice_pares(PARES)
    folds = asignar_folds(indice)
    ids_tv = list(folds.index)
    ids_test = {s: list(indice[(indice["split"] == s) & indice["validada"]]["id"]) for s in SPLITS_TEST}
    print(f"{len(COMBINACIONES)} combinaciones × {len(ids_tv)} pares de train + val", flush=True)

    with Pool() as pool:
        iu = np.stack(pool.map(recorrer_grilla, ids_tv, chunksize=4))   # (pares, combinaciones, 2)

    umbrales = []

    # ---- K-fold: umbrales con 4 folds, IoU en el quinto (mismos folds que resultados/kfold/modelos.md)
    filas = []
    for nombre, candidatas in [("reglas multiespectrales", range(len(COMBINACIONES))), ("solo brillo", SOLO_BRILLO)]:
        candidatas = list(candidatas)
        for k in sorted(folds.unique()):
            entrena = np.where(folds.values != k)[0]
            valida = np.where(folds.values == k)[0]
            mejor = candidatas[elegir(iu[:, candidatas], entrena)[0]]
            suma = iu[valida, mejor].sum(0)
            filas.append(dict(linea_base=nombre, fold=k, pares_val=len(valida), iou_val=suma[0] / suma[1]))
            umbrales.append(dict(linea_base=nombre, eleccion=f"fold {k}", **COMBINACIONES[mejor].como_dict()))
    kfold = pd.DataFrame(filas)
    kfold.to_csv(f"{SALIDA}/kfold.csv", index=False)
    print(kfold.groupby("linea_base")["iou_val"].agg(["mean", "std"]).round(3), flush=True)

    # ---- test: umbrales con todo train + val
    todos = np.arange(len(ids_tv))
    elegidas = {}
    for nombre, condicion in ABLACIONES.items():
        candidatas = [i for i, r in enumerate(COMBINACIONES) if condicion(r)]
        mejor = candidatas[elegir(iu[:, candidatas], todos)[0]]
        elegidas[nombre] = COMBINACIONES[mejor]
        umbrales.append(dict(linea_base=nombre, eleccion="train + val", **COMBINACIONES[mejor].como_dict()))
    pd.DataFrame(umbrales).to_csv(f"{SALIDA}/umbrales.csv", index=False)

    siamesa = predecir_siamesa([i for s in SPLITS_TEST for i in ids_test[s]])
    rng = np.random.default_rng(0)
    filas, ablacion, boot = [], [], []
    for split in SPLITS_TEST:
        ids = ids_test[split]
        base = {n: [prediccion(i, r) for i in ids] for n, r in elegidas.items()}
        reales = [real for real, _ in base["todas las reglas"]]
        for nombre in ABLACIONES:
            ablacion.append(dict(split=split, variante=nombre, **metricas(base[nombre])))
        modelos = {
            "línea de base: solo brillo": base["solo brillo (línea de base anterior)"],
            "línea de base: reglas multiespectrales": base["todas las reglas"],
            "siamesa": list(zip(reales, (siamesa[i] for i in ids))),
            f"siamesa + objetos ≥ {MINIMO_PX} px": list(zip(reales, (filtrar_chicos(siamesa[i], MINIMO_PX) for i in ids))),
        }
        for nombre, pares in modelos.items():
            filas.append(dict(split=split, modelo=nombre, **metricas(pares)))
        iu_mod = {n: np.array([interseccion_union(r, p) for r, p in pares]) for n, pares in modelos.items()}
        for a, b in [("siamesa", "línea de base: reglas multiespectrales"),
                     (f"siamesa + objetos ≥ {MINIMO_PX} px", "línea de base: reglas multiespectrales"),
                     ("línea de base: reglas multiespectrales", "línea de base: solo brillo")]:
            ia, ib = iu_mod[a].sum(0), iu_mod[b].sum(0)
            lo, hi = bootstrap_pareado(iu_mod[a], iu_mod[b], rng)
            boot.append(dict(split=split, comparacion=f"{a} − {b}", diferencia=ia[0] / ia[1] - ib[0] / ib[1],
                             ic95_inf=lo, ic95_sup=hi))

    for tabla, archivo in [(filas, "test"), (ablacion, "ablacion"), (boot, "bootstrap")]:
        df = pd.DataFrame(tabla)
        df.to_csv(f"{SALIDA}/{archivo}.csv", index=False)
        print(df.round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(umbrales).to_string(index=False))


if __name__ == "__main__":
    main()
