"""
Revisar a ojo la muestra de 20 detecciones sin registro del backtesting (#22).

Uso, parada en la carpeta del repo (necesita modelos/<MODELO>/final.pt y final.json, y las credenciales
de Earth Engine para leer el bucket):

    python scripts/revisar_sin_registro.py                  los 20 de resultados/backtesting/muestra_para_revisar.csv
    python scripts/revisar_sin_registro.py <lugar> […]      solo esos lugares
    python scripts/revisar_sin_registro.py --informe        la figura del informe (4 ejemplos)

La clasificación a ojo de los 20 está en resultados/backtesting/revision_sin_registro.csv.

Por cada lugar deja revision/sin_registro/<lugar>.png con:
1. El par de su primer mes (m − 6, m): T1, T2, caída de NDVI y T2 con lo que predice el modelo (rojo =
   locación, celeste = pileta), el lugar (blanco) y los pozos del padrón completo (naranja).
2. El lugar ampliado (640 m) en varios meses, de 2019 a 2023, para ver si es una obra que queda
   (locación, camino, cantera) o algo que va y viene (agua, humedad, sombra).
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath("src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from revisar_backtesting import MODELO, RESULTADOS, ZOOM, encuadre_central, mes, ndvi, rgb
from vmseg.armar_pares import pozos_todos
from vmseg.backtesting import MARGEN, SEPARACION, encuadres_backtesting, par_del_mes, predecir, preparar_entrada
from vmseg.generar_pares import a_reflectancia, entorno_gdal, leer_recorte, ruta_mes
from vmseg.recorte import LOCACION, PILETA, RESOLUCION, TAMANO

SALIDA = "revision/sin_registro"


def figura(lugar, encuadres, pozos, model, info, leer):
    zona, x, y = lugar["zona"], lugar["x"], lugar["y"]
    e = encuadre_central(encuadres, x, y)
    col, fila = (x - e["x_min"]) / RESOLUCION, (e["y_max"] - y) / RESOLUCION
    primero, ultimo = pd.Period(lugar["primer_mes"], "M"), pd.Period(lugar["ultimo_mes"], "M")
    t1_mes, t2_mes = par_del_mes(str(primero), SEPARACION)
    t1, t2 = leer(zona, t1_mes, e), leer(zona, t2_mes, e)
    pred = predecir(model, [preparar_entrada(t1, t2, info)])[0]

    lado = TAMANO * RESOLUCION
    cerca = pozos[(pozos["x"].between(e["x_min"], e["x_min"] + lado)) & (pozos["y"].between(e["y_max"] - lado, e["y_max"]))]

    fig = plt.figure(figsize=(28, 13))
    grid = fig.add_gridspec(2, 20, height_ratios=[7, 4.2])
    paneles = [(rgb(t1), f"T1 {t1_mes}"), (rgb(t2), f"T2 {t2_mes} (primer mes de la detección)"),
               (np.nan_to_num(ndvi(t1) - ndvi(t2)), "Caída de NDVI (blanco = se perdió vegetación)"),
               (rgb(t2), "T2 con la predicción y los pozos del padrón")]
    for k, (img, titulo) in enumerate(paneles):
        ax = fig.add_subplot(grid[0, 5 * k:5 * k + 5])
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0 if img.ndim == 2 else None,
                  vmax=0.15 if img.ndim == 2 else None)
        ax.contour(pred == LOCACION, levels=[0.5], colors="red", linewidths=2 if k == 3 else 0.8)
        ax.contour(pred == PILETA, levels=[0.5], colors="cyan", linewidths=2 if k == 3 else 0.8)
        ax.add_patch(plt.Circle((col, fila), 2 * MARGEN / RESOLUCION, fill=False, color="white", lw=1.5, ls="--"))
        if k == 3:
            for _, p in cerca.iterrows():
                ax.plot((p["x"] - e["x_min"]) / RESOLUCION, (e["y_max"] - p["y"]) / RESOLUCION, "^",
                        color="orange", mec="black", ms=6)
        ax.set_title(titulo, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])

    candidatos = [pd.Period("2019-01", "M"), primero - SEPARACION, primero, ultimo, ultimo + 6, pd.Period("2023-12", "M")]
    meses = sorted({mes(p) for p in candidatos if mes(p)})
    f0, c0 = int(fila) - ZOOM, int(col) - ZOOM
    for k, mm in enumerate(meses[:5]):
        ax = fig.add_subplot(grid[1, 4 * k:4 * k + 4])
        img = rgb(leer(zona, mm, e))
        ax.imshow(img[max(f0, 0):f0 + 2 * ZOOM, max(c0, 0):c0 + 2 * ZOOM],
                  extent=(max(c0, 0), c0 + 2 * ZOOM, f0 + 2 * ZOOM, max(f0, 0)))
        ax.add_patch(plt.Circle((col, fila), 2 * MARGEN / RESOLUCION, fill=False, color="yellow", lw=1.5, ls="--"))
        marca = " ← primer mes" if mm == str(primero) else (" ← último mes" if mm == str(ultimo) else "")
        ax.set_title(mm + marca, fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Lugar {lugar['lugar']} ({zona}) · detectado de {lugar['primer_mes']} a {lugar['ultimo_mes']} "
                 f"en {lugar['meses']} meses · área máx. {lugar['area_max_px']} px · "
                 f"{lugar['lat']:.5f}, {lugar['lon']:.5f}", fontsize=16)
    fig.tight_layout()
    os.makedirs(SALIDA, exist_ok=True)
    ruta = os.path.join(SALIDA, f"{lugar['lugar']}.png")
    fig.savefig(ruta, dpi=70)
    plt.close(fig)
    return ruta


EJEMPLOS_INFORME = {165: "Otra infraestructura", 182: "Embalse", 15: "Barda en invierno", 160: "Río en crecida"}


def figura_informe(muestra, model, info, leer, ruta="informe_sin_registro.png", medio=48):
    """Una columna por ejemplo: T1 arriba y T2 con la predicción abajo, recortados a 2 × `medio` píxeles."""
    fig, axs = plt.subplots(2, len(EJEMPLOS_INFORME), figsize=(10, 5.4))
    for k, (i, nombre) in enumerate(EJEMPLOS_INFORME.items()):
        lugar = muestra.set_index("lugar").loc[i]
        e = encuadre_central(encuadres_backtesting(lugar["zona"]), lugar["x"], lugar["y"])
        col, fila = (lugar["x"] - e["x_min"]) / RESOLUCION, (e["y_max"] - lugar["y"]) / RESOLUCION
        t1_mes, t2_mes = par_del_mes(lugar["primer_mes"], SEPARACION)
        t1, t2 = leer(lugar["zona"], t1_mes, e), leer(lugar["zona"], t2_mes, e)
        pred = predecir(model, [preparar_entrada(t1, t2, info)])[0]
        f0 = min(max(int(fila) - medio, 0), TAMANO - 2 * medio)
        c0 = min(max(int(col) - medio, 0), TAMANO - 2 * medio)
        recorte = (slice(f0, f0 + 2 * medio), slice(c0, c0 + 2 * medio))
        for r, (img, mm) in enumerate(((t1, t1_mes), (t2, t2_mes))):
            ax = axs[r, k]
            ax.imshow(rgb(img)[recorte])
            if r == 1:
                ax.contour(np.isin(pred, (LOCACION, PILETA))[recorte], levels=[0.5], colors="red", linewidths=1.2)
            ax.set_title(f"{nombre}\n{mm}" if r == 0 else mm, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)
    return ruta


def main(ids):
    import torch

    from vmseg.config import DatasetConfig
    from vmseg.siamesa import crear_modelo, nombres_canales

    muestra = pd.read_csv(f"{RESULTADOS}/muestra_para_revisar.csv")
    informe = "--informe" in ids
    ids = [i for i in ids if i != "--informe"]
    if ids:
        muestra = muestra[muestra["lugar"].isin([int(i) for i in ids])]

    info = json.load(open(f"modelos/{MODELO}/final.json"))
    config = DatasetConfig(bandas=tuple(info["bandas"]), indices=info["indices"], num_classes=info["num_classes"])
    model = crear_modelo(info["arquitectura"], nombres_canales(config), num_classes=info["num_classes"], modo=info["modo"])
    model.load_state_dict(torch.load(f"modelos/{MODELO}/final.pt", map_location="cpu"))
    model.eval()

    def leer(zona, m, e):
        with rasterio.open(ruta_mes(zona, m)) as src:
            return a_reflectancia(leer_recorte(src, e["x_min"], e["y_max"]))

    with rasterio.Env(**entorno_gdal()):
        if informe:
            print(figura_informe(muestra, model, info, leer, ruta=f"{SALIDA}/informe_sin_registro.png"))
            return
        for zona, muestra_z in muestra.groupby("zona"):
            encuadres, pozos = encuadres_backtesting(zona), pozos_todos(zona)
            for _, lugar in muestra_z.iterrows():
                print(f"{lugar['lugar']} ({zona}): {figura(lugar, encuadres, pozos, model, info, leer)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
