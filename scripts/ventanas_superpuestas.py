"""
#67: el modelo final en los dos test, sin y con ventanas superpuestas (src/vmseg/ventanas.py).

    python scripts/ventanas_superpuestas.py

Necesita los pares en data/pares/, las imágenes mensuales de los meses de test en
data/imagenes/<zona>/ (gs://vmseg-imagenes/<zona>/) y el modelo final en
runs/modelos_finales/modelo1_siamesa_6b_finetuning/. Escribe en resultados/ventanas/:

- metricas.csv: IoU, precisión y recall por objeto en cada test, sin y con ventanas, sin y con el
  filtro de 50 px.
- errores_tipo_a.csv: cada error de tipo A (borde del recorte) de resultados/errores/clasificacion.csv
  y si sigue con ventanas.
- errores.csv: los errores por objeto con ventanas (FP y FN), para compararlos con resultados/errores/.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from vmseg.backtesting import preparar_entrada
from vmseg.config import DatasetConfig
from vmseg.linea_base import MINIMO_PX, filtrar_chicos
from vmseg.metricas import emparejar, evaluar, objetos
from vmseg.par import leer_indice_pares, leer_par
from vmseg.recorte import LOCACION, PILETA, SIN_ETIQUETA
from vmseg.siamesa import crear_modelo, nombres_canales
from vmseg.ventanas import MARGEN, leer_con_margen, predecir_ventanas, recortar_centro

PARES = "data/pares"
IMAGENES = "data/imagenes"
DIR_MODELO = "runs/modelos_finales/modelo1_siamesa_6b_finetuning"
SALIDA = "resultados/ventanas"
SPLITS_TEST = ["test_anelo", "test_externo"]
DISTANCIA_MISMO_ERROR = 22   # px entre centroides para decir que un error sigue (ver errores.md: recuadros de 44 px)


def cargar_modelo(device):
    info = json.load(open(f"{DIR_MODELO}/final.json"))
    config = DatasetConfig(bandas=tuple(info["bandas"]), indices=info["indices"], num_classes=info["num_classes"])
    model = crear_modelo(info["arquitectura"], nombres_canales(config), num_classes=info["num_classes"],
                         modo=info["modo"])
    model.load_state_dict(torch.load(f"{DIR_MODELO}/final.pt", map_location="cpu"))
    model = model.to(device).eval()

    def prob_locacion(x):
        with torch.no_grad():
            logits = model(torch.from_numpy(np.ascontiguousarray(x)).to(device))
            return torch.softmax(logits, dim=1)[:, LOCACION].cpu().numpy()

    return prob_locacion, info


def errores_por_objeto(pid, real, pred):
    """Una fila por objeto mal predicho (FN: real sin pareja; FP: predicho sin pareja), con su centroide."""
    et_real, n_real = objetos(real, LOCACION)
    et_pred, n_pred = objetos(pred, LOCACION)
    pares = emparejar(et_real, n_real, et_pred, n_pred)
    con_pareja = {"FN": {r for r, _, _ in pares}, "FP": {p for _, p, _ in pares}}
    filas = []
    for tipo, et, n in [("FN", et_real, n_real), ("FP", et_pred, n_pred)]:
        for k in range(1, n + 1):
            if k not in con_pareja[tipo]:
                f, c = np.nonzero(et == k)
                filas.append(dict(id=pid, tipo=tipo, area=len(f), cy=int(f.mean()), cx=int(c.mean())))
    return filas


def metricas(pares):
    loc = evaluar(pares)[0].loc["locacion"]
    return dict(iou_pixel=loc["iou"], vp=int(loc["vp"]), fp=int(loc["fp"]), fn=int(loc["fn"]),
                precision_obj=loc["precision"], recall_obj=loc["recall"])


def main():
    os.makedirs(SALIDA, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    prob_locacion, info = cargar_modelo(device)
    indice = leer_indice_pares(PARES)
    indice = indice[indice["split"].isin(SPLITS_TEST) & indice["validada"]]

    preds, distintos = {}, 0
    for par in indice.itertuples():
        t1, t2, real = leer_par(PARES, par.id)
        real = np.where(real == PILETA, LOCACION, real)
        g1 = leer_con_margen(f"{IMAGENES}/{par.zona}/{par.mes_t1}.tif", par.x_min, par.y_max)
        g2 = leer_con_margen(f"{IMAGENES}/{par.zona}/{par.mes_t2}.tif", par.x_min, par.y_max)
        # control: el centro de la ventana grande es el recorte del par
        if not (np.allclose(recortar_centro(g1), t1, equal_nan=True) and np.allclose(recortar_centro(g2), t2, equal_nan=True)):
            distintos += 1
        sin = prob_locacion(preparar_entrada(t1, t2, info)[None])[0]
        grande = predecir_ventanas(prob_locacion, preparar_entrada(g1, g2, info)) > 0.5
        con = recortar_centro(grande, MARGEN)
        # el filtro de tamaño medido con contexto: el área del objeto entero, no solo lo que entra en el encuadre
        con_filtro = recortar_centro(filtrar_chicos(grande, MINIMO_PX), MARGEN)
        ignorar = real == SIN_ETIQUETA
        preds[par.id] = dict(split=par.split, real=real,
                             sin=np.where(ignorar, 0, sin > 0.5).astype(np.uint8),
                             con=np.where(ignorar, 0, con).astype(np.uint8),
                             con_filtro=np.where(ignorar, 0, con_filtro).astype(np.uint8))
    print(f"{len(preds)} pares; {distintos} con el centro distinto del recorte del par", flush=True)

    filas = []
    for split in SPLITS_TEST:
        ids = [i for i, p in preds.items() if p["split"] == split]
        for metodo in ("sin", "con"):
            for filtro, minimo in (("sin filtro", 0), (f"objetos ≥ {MINIMO_PX} px", MINIMO_PX)):
                pares = [(preds[i]["real"], filtrar_chicos(preds[i][metodo], minimo)) for i in ids]
                filas.append(dict(split=split, ventanas=metodo, filtro=filtro, **metricas(pares)))
        pares = [(preds[i]["real"], preds[i]["con_filtro"]) for i in ids]
        filas.append(dict(split=split, ventanas="con", filtro=f"objetos ≥ {MINIMO_PX} px medidos con contexto",
                          **metricas(pares)))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(f"{SALIDA}/metricas.csv", index=False)
    print(tabla.round(3).to_string(index=False), flush=True)

    # errores de tipo A: ¿siguen con ventanas? (sin filtro de tamaño, como en la clasificación)
    errores = pd.DataFrame([e for i, p in preds.items() for e in errores_por_objeto(i, p["real"], p["con"])])
    errores.to_csv(f"{SALIDA}/errores.csv", index=False)
    clasif = pd.read_csv("resultados/errores/clasificacion.csv")
    tipo_a = clasif[clasif["categoria"] == "A_borde"].copy()
    sigue = []
    for e in tipo_a.itertuples():
        mismos = errores[(errores["id"] == e.id) & (errores["tipo"] == e.tipo)]
        d = np.hypot(mismos["cy"] - e.cy, mismos["cx"] - e.cx)
        sigue.append(bool((d <= DISTANCIA_MISMO_ERROR).any()))
    tipo_a["sigue_con_ventanas"] = sigue
    tipo_a.to_csv(f"{SALIDA}/errores_tipo_a.csv", index=False)
    print(tipo_a[["id", "tipo", "comentario", "sigue_con_ventanas"]].to_string(index=False))
    print(f"Errores de tipo A resueltos: {(~tipo_a['sigue_con_ventanas']).sum()} de {len(tipo_a)}")
    print(f"Errores por objeto con ventanas: {len(errores)} ({(errores['tipo'] == 'FP').sum()} FP, "
          f"{(errores['tipo'] == 'FN').sum()} FN); sin ventanas eran 28 (21 FP, 7 FN)")


if __name__ == "__main__":
    main()
