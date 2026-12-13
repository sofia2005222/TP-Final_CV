"""
Hard mining, idea 2 (#62): corre el modelo final mes a mes sobre los encuadres de train y val de Añelo y
deja los candidatos a negativos difíciles en data/candidatos_negativos_dificiles.csv (reglas en
src/vmseg/hard_mining.py).

    python scripts/hard_mining_backtesting.py

Necesita las imágenes mensuales de Añelo en data/imagenes/anelo/ (gs://vmseg-imagenes/anelo/) y el modelo
final en runs/modelos_finales/modelo1_siamesa_6b_finetuning/. Las detecciones crudas (encuadre × mes)
quedan en resultados/hard_mining/detecciones_train_val.csv.
"""
import json
import os

import pandas as pd
import torch
from tqdm import tqdm

from vmseg.armar_pares import meses_invalidos, pozos_todos
from vmseg.backtesting import (SEPARACION, analizar_mes, leer_encuadres, meses_backtesting, meses_validos,
                               par_del_mes, predecir, preparar_entrada)
from vmseg.config import DatasetConfig
from vmseg.encuadres import encuadres
from vmseg.hard_mining import candidatos, encuadres_hard_mining
from vmseg.indice import RUTA_INDICE
from vmseg.siamesa import crear_modelo, nombres_canales

ZONA = "anelo"
IMAGENES = f"data/imagenes/{ZONA}"
DIR_MODELO = "runs/modelos_finales/modelo1_siamesa_6b_finetuning"
SALIDA = "resultados/hard_mining"
RUTA_CANDIDATOS = "data/candidatos_negativos_dificiles.csv"


def cargar_modelo(device):
    info = json.load(open(f"{DIR_MODELO}/final.json"))
    config = DatasetConfig(bandas=tuple(info["bandas"]), indices=info["indices"], num_classes=info["num_classes"])
    model = crear_modelo(info["arquitectura"], nombres_canales(config), num_classes=info["num_classes"],
                         modo=info["modo"])
    model.load_state_dict(torch.load(f"{DIR_MODELO}/final.pt", map_location="cpu"))
    return model.to(device).eval(), info


def main():
    os.makedirs(SALIDA, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model, info = cargar_modelo(device)
    enc = encuadres_hard_mining(encuadres(ZONA))
    pozos = pozos_todos(ZONA)
    validos = meses_validos(pd.read_csv(RUTA_INDICE), separacion=SEPARACION)
    valido = validos[validos["zona"] == ZONA].set_index("mes")["valido"]
    sin_casos = pd.DataFrame(dict(locacion_id=pd.Series(dtype=int), x=pd.Series(dtype=float), y=pd.Series(dtype=float)))
    print(f"{len(enc)} encuadres de train y val, {len(pozos)} pozos del padrón completo, device {device}")

    detecciones = []
    for m in tqdm(meses_backtesting()):
        if not valido.get(m, False):
            continue
        t1_mes, t2_mes = par_del_mes(m, SEPARACION)
        t1s = leer_encuadres(f"{IMAGENES}/{t1_mes}.tif", enc)
        t2s = leer_encuadres(f"{IMAGENES}/{t2_mes}.tif", enc)
        preds = predecir(model, [preparar_entrada(a, b, info) for a, b in zip(t1s, t2s)], device)
        _, det = analizar_mes(m, preds, enc, sin_casos, pozos)
        if len(det):
            detecciones.append(det)
    detecciones = pd.concat(detecciones, ignore_index=True)
    detecciones.to_csv(f"{SALIDA}/detecciones_train_val.csv", index=False)
    print(f"{len(detecciones)} detecciones sin registro (encuadre × mes)")

    c = candidatos(detecciones, enc, pozos, meses_invalidos(ZONA))
    c.to_csv(RUTA_CANDIDATOS, index=False)
    print(f"{len(c)} candidatos en {RUTA_CANDIDATOS}")
    print(c.groupby(["split", "bloque"]).size().rename("candidatos").to_string())


if __name__ == "__main__":
    main()
