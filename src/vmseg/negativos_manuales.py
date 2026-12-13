"""
Hard mining, idea 1 (#63): buscar manchas claras que no son locación en las imágenes mensuales.

En vez de recorrer Google Earth (fechas sueltas, otra resolución), se buscan en las mismas medianas
mensuales de Sentinel-2 que ve el modelo, solo en los encuadres de `train` y `val` de Añelo. Para cada
mes m se compara (m − 6, m) y se marcan los píxeles que **aparecen** con alguno de estos cambios:

- **nieve:** NDSI en T2 > `NDSI_NIEVE` y en T1 < `NDSI_ANTES` (la nieve es clara en el verde y oscura en
  el SWIR), con el NIR de T2 > `NIR_NIEVE` para no confundirla con agua, que también tiene NDSI alto;
- **agua:** NDWI en T2 > `NDWI_AGUA` y en T1 < `NDWI_ANTES`;
- **suelo claro:** el brillo visible sube más que `BRILLO` sin ser nieve ni agua (salitrales, canteras,
  caminos, obras… y también locaciones nuevas: por eso se descartan los lugares con un pozo cerca).

Los índices son los de la línea de base (`vmseg.linea_base.indices`). Después: apertura de 3 × 3,
objetos entre `MIN_PX` y `MAX_PX` (una nevada que cubre medio bloque no se parece a una locación), un
lugar por mancha repetida en varios meses, y descarte de los lugares con un pozo del padrón completo a
menos de 100 m o con un candidato de #62 a menos de 200 m. Cada candidato se mira a ojo en la galería
del notebook (notebooks/negativos_manuales.ipynb) y se eligen 20–30 variados.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from vmseg.armar_pares import margen
from vmseg.backtesting import etiquetar_lugares
from vmseg.hard_mining import COLUMNAS, distancia_al_pozo, elegir_par
from vmseg.linea_base import B8, CUADRADO, indices
from vmseg.recorte import TAMANO

NDSI_NIEVE, NDSI_ANTES, NIR_NIEVE = 0.4, 0.2, 0.11
NDWI_AGUA, NDWI_ANTES = 0.0, -0.1
BRILLO = 0.05
MIN_PX, MAX_PX = 25, 2000
DISTANCIA_POZO = 100        # m
DISTANCIA_CANDIDATO = 200   # m a un candidato de #62 (para no repetir)
TIPOS = ("nieve", "agua", "suelo claro")


def zona_permitida(forma, transform, encuadres, lado=TAMANO):
    """Máscara (H, W) con True dentro de algún encuadre de la tabla (x_min, y_max) en la grilla de la imagen."""
    permitido = np.zeros(forma, dtype=bool)
    for e in encuadres.itertuples():
        col = int(round((e.x_min - transform.c) / transform.a))
        fila = int(round((e.y_max - transform.f) / transform.e))
        f0, c0 = max(fila, 0), max(col, 0)
        permitido[f0:max(fila + lado, 0), c0:max(col + lado, 0)] = True
    return permitido


def clases_de_cambio(t1, t2):
    """
    Por píxel: 0 = nada, 1 = aparece nieve, 2 = aparece agua, 3 = se aclara el suelo (sin ser nieve ni
    agua). t1, t2: (6, H, W) en reflectancia; sin dato (NaN) → 0.
    """
    i1, i2 = indices(t1), indices(t2)
    with np.errstate(invalid="ignore"):
        # el agua también tiene NDSI alto: la nieve además es clara en el NIR (regla clásica de MODIS)
        nieve_t2 = (i2["ndsi"] > NDSI_NIEVE) & (t2[B8] > NIR_NIEVE)
        agua_t2 = (i2["ndwi"] > NDWI_AGUA) & ~nieve_t2
        nieve = nieve_t2 & (i1["ndsi"] < NDSI_ANTES)
        agua = agua_t2 & (i1["ndwi"] < NDWI_ANTES)
        claro = (i2["brillo"] - i1["brillo"] > BRILLO) & ~nieve_t2 & ~agua_t2
    clase = np.zeros(t1.shape[1:], dtype=np.uint8)
    clase[nieve], clase[agua], clase[claro] = 1, 2, 3
    clase[np.isnan(t1).any(axis=0) | np.isnan(t2).any(axis=0)] = 0
    return clase


def manchas(clase, permitido, transform, mes, min_px=MIN_PX, max_px=MAX_PX):
    """
    Objetos de cambio (vecindad de 8, tras una apertura de 3 × 3) dentro de `permitido`, con su tipo (el
    más frecuente entre sus píxeles), área y centroide en metros. Una fila por objeto.
    """
    columnas = ["mes", "tipo", "area_px", "x", "y"]
    marca = ndimage.binary_opening((clase > 0) & permitido, CUADRADO)
    et, n = ndimage.label(marca, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame(columns=columnas)
    ids = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(et), et, ids)
    filas, cols = np.array(ndimage.center_of_mass(marca, et, ids)).T
    conteo = np.stack([ndimage.sum(clase == k, et, ids) for k in (1, 2, 3)], axis=1)
    tipo = np.array(TIPOS)[conteo.argmax(axis=1)]
    x = transform.c + (cols + 0.5) * transform.a
    y = transform.f + (filas + 0.5) * transform.e
    d = pd.DataFrame(dict(mes=mes, tipo=tipo, area_px=area.astype(int), x=x, y=y))
    return d[(d["area_px"] >= min_px) & (d["area_px"] <= max_px)].reset_index(drop=True)[columnas]


def candidatos_manuales(detecciones, encuadres, pozos, invalidos, candidatos_62=None,
                        distancia_pozo=DISTANCIA_POZO, distancia_candidato=DISTANCIA_CANDIDATO):
    """
    Manchas de todos los meses (mes, tipo, area_px, x, y) → un candidato por lugar, con las mismas reglas
    que #62 (`hard_mining.elegir_par`: encuadre más lejos del borde, T2 = mes de la mancha más grande,
    T1 = T2 − 6, sin meses inválidos ni pozos nuevos cerca) y las mismas columnas, más `tipo` (el más
    frecuente) y `mes` (= T2). Sin lugares con un pozo a menos de `distancia_pozo` m ni con un candidato
    de #62 a menos de `distancia_candidato` m.

    encuadres: los de train y val (`hard_mining.encuadres_hard_mining`). pozos: `armar_pares.pozos_todos`.
    """
    from vmseg.backtesting import a_lon_lat

    columnas = ["id", "tipo", "mes"] + COLUMNAS
    if len(detecciones) == 0:
        return pd.DataFrame(columns=columnas)
    d = etiquetar_lugares(detecciones)
    filas = []
    for lugar, g in d.groupby("lugar"):
        x, y = g["x"].mean(), g["y"].mean()
        if distancia_al_pozo([x], [y], pozos)[0] < distancia_pozo:
            continue
        if candidatos_62 is not None and len(candidatos_62) and \
                distancia_al_pozo([x], [y], candidatos_62)[0] < distancia_candidato:
            continue
        # cada mancha, en cada encuadre de train o val que contiene el lugar (lo que espera elegir_par)
        adentro = encuadres[margen(x, y, encuadres).values >= 0]
        if len(adentro) == 0:
            continue
        g_enc = g.merge(adentro[["encuadre"]], how="cross")
        par = elegir_par(g_enc, encuadres, pozos, invalidos)
        if par is None:
            continue
        lon, lat = (float(v[0]) for v in a_lon_lat([x], [y]))
        filas.append(dict(lugar=int(lugar), tipo=g["tipo"].mode().iloc[0], mes=par["mes_t2"], x=x, y=y,
                          lon=lon, lat=lat, meses_detectado=g["mes"].nunique(), origen="manual", **par))
    c = pd.DataFrame(filas, columns=columnas[1:])
    c = c.sort_values(["tipo", "area_px"], ascending=[True, False]).reset_index(drop=True)
    c.insert(0, "id", range(len(c)))
    return c


def elegidos_a_csv(candidatos, elegidos):
    """
    Los candidatos elegidos a mano → filas de data/negativos_manuales.csv (mismas columnas que los de
    #62, más tipo y mes). `elegidos`: {id: tipo o None}; None deja el tipo automático y un texto lo
    corrige (p. ej. "salitral", "cantera", "camino").
    """
    c = candidatos.set_index("id")
    filas = []
    for i, tipo in elegidos.items():
        r = c.loc[i].to_dict()
        r["tipo_automatico"] = r["tipo"]
        r["tipo"] = tipo or r["tipo"]
        filas.append(r)
    return pd.DataFrame(filas).drop(columns=[], errors="ignore")
