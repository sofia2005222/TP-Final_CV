"""
Hard mining, idea 2 (#62): candidatos a negativos difíciles desde las detecciones sin registro.

El backtesting (#26) solo corrió sobre los bloques de test, así que sus detecciones sin registro no
sirven para entrenar. Acá se corre el mismo detector sobre los bloques de `train` y `val` de Añelo
(notebooks/hard_mining.ipynb) y estas funciones convierten esas detecciones en candidatos:

1. se agrupan las que son el mismo lugar (`etiquetar_lugares`, a menos de 100 m);
2. se descartan los lugares con algún pozo del padrón completo a menos de `DISTANCIA_POZO` m del
   centroide (cualquier formación y fecha: una mancha que después se perfora es una locación, no un
   negativo);
3. para cada lugar queda un par (T1, T2): T2 es el mes en que la mancha se ve más grande y T1, seis
   meses antes; el encuadre es aquel en que el centroide queda más lejos del borde.

Los candidatos todavía hay que revisarlos a ojo (#64): alguno puede ser una locación sin registrar.
"""

import numpy as np
import pandas as pd

from vmseg.backtesting import SEPARACION, etiquetar_lugares, par_del_mes
from vmseg.recorte import RESOLUCION

SPLITS_MINERIA = ("train", "val")   # nunca test: no hay que mirar los bloques de test
DISTANCIA_POZO = 100                # m entre el centroide del lugar y el pozo más cercano
DISTANCIA_LUGAR = 100               # m para juntar detecciones del mismo lugar
LADO = 256                          # px de un encuadre

COLUMNAS = ["lugar", "zona", "encuadre", "bloque", "split", "mes_t1", "mes_t2", "x", "y",
            "area_px", "meses", "primer_mes", "ultimo_mes", "dist_pozo_m", "dist_borde_px", "origen"]


def distancia_al_borde(x, y, x_min, y_max, resolucion=RESOLUCION, lado=LADO):
    """Píxeles entre el punto (x, y) y el borde más cercano del encuadre (negativo si queda afuera)."""
    col = (np.asarray(x, dtype=float) - np.asarray(x_min, dtype=float)) / resolucion
    fila = (np.asarray(y_max, dtype=float) - np.asarray(y, dtype=float)) / resolucion
    return np.minimum.reduce([col, fila, lado - col, lado - fila])


def distancia_a_pozos(x, y, pozos_x, pozos_y):
    """Metros entre cada punto y el pozo más cercano (inf si no hay pozos)."""
    from scipy.spatial import cKDTree

    x = np.asarray(x, dtype=float)
    if len(pozos_x) == 0:
        return np.full(len(x), np.inf)
    arbol = cKDTree(np.column_stack([np.asarray(pozos_x, float), np.asarray(pozos_y, float)]))
    dist, _ = arbol.query(np.column_stack([x, np.asarray(y, float)]))
    return dist


def candidatos_negativos(detecciones, encuadres, pozos, splits=SPLITS_MINERIA,
                         distancia_pozo=DISTANCIA_POZO, distancia_lugar=DISTANCIA_LUGAR,
                         separacion=SEPARACION, origen="backtesting"):
    """
    Detecciones sin registro de una zona (mes, encuadre, objeto, area_px, x, y) → un candidato por lugar.

    `encuadres`: tabla de encuadres (encuadre, zona, bloque, split, x_min, y_max), para el bloque, el
    split y la distancia al borde. `pozos`: x, y de todos los pozos del padrón de la zona.
    Solo quedan detecciones de encuadres cuyo split está en `splits`.
    """
    info = encuadres.set_index("encuadre")
    d = detecciones[detecciones["encuadre"].isin(info.index)].copy()
    d = d[d["encuadre"].map(info["split"]).isin(splits)]
    if len(d) == 0:
        return pd.DataFrame(columns=COLUMNAS)

    d = etiquetar_lugares(d, distancia_lugar)
    e = info.loc[d["encuadre"]]
    d["zona"] = e["zona"].values
    d["bloque"] = e["bloque"].values
    d["split"] = e["split"].values
    d["dist_borde_px"] = distancia_al_borde(d["x"], d["y"], e["x_min"].values, e["y_max"].values)

    filas = []
    for lugar, g in d.groupby("lugar"):
        cx, cy = g["x"].mean(), g["y"].mean()
        # el mes en que la mancha se ve más grande; en ese mes, el encuadre donde queda más adentro
        mes = g.loc[g["area_px"].idxmax(), "mes"]
        elegida = g[g["mes"] == mes].sort_values(["dist_borde_px", "area_px"], ascending=False).iloc[0]
        t1, t2 = par_del_mes(mes, separacion)
        filas.append(dict(lugar=int(lugar), zona=elegida["zona"], encuadre=elegida["encuadre"],
                          bloque=int(elegida["bloque"]), split=elegida["split"], mes_t1=t1, mes_t2=t2,
                          x=cx, y=cy, area_px=int(g["area_px"].max()), meses=int(g["mes"].nunique()),
                          primer_mes=g["mes"].min(), ultimo_mes=g["mes"].max(),
                          dist_borde_px=float(elegida["dist_borde_px"]), origen=origen))
    c = pd.DataFrame(filas)
    c["dist_pozo_m"] = distancia_a_pozos(c["x"], c["y"], pozos["x"], pozos["y"])
    c = c[c["dist_pozo_m"] >= distancia_pozo]
    c = c.sort_values(["meses", "area_px"], ascending=False).reset_index(drop=True)
    return c[COLUMNAS]


def por_bloque(candidatos):
    """Cantidad de candidatos por zona, split y bloque."""
    if len(candidatos) == 0:
        return pd.DataFrame(columns=["zona", "split", "bloque", "candidatos"])
    return (candidatos.groupby(["zona", "split", "bloque"]).size().rename("candidatos")
            .reset_index().sort_values(["zona", "bloque"]).reset_index(drop=True))
