"""
Hard mining (#64): juntar los candidatos de las dos ideas y armar los pares de negativos difíciles.

- Idea 2 (#62): `data/candidatos_negativos_dificiles.csv`, lo que marca el modelo lejos de todo pozo en
  train y val. Hay que mirarlos: alguno puede ser una locación sin registrar.
- Idea 1 (#63): `data/negativos_manuales.csv`, ya elegidos a ojo en la galería.

Los elegidos se convierten en pares con máscara vacía (todo fondo, o sea validados) en su bloque y su
split, con las columnas de `data/indice_pares.csv`. Van en un índice aparte,
`indice_negativos_dificiles.csv` (en el repo y en gs://vmseg-imagenes/pares/), para que los
entrenamientos que no los piden no cambien: se suman con `DatasetConfig(negativos_dificiles=True)` y
no cambian los folds del K-fold (`dataset_pares.asignar_folds`).
"""
import numpy as np
import pandas as pd

from vmseg.par import COLUMNAS_INDICE_PARES
from vmseg.recorte import CRS

COLUMNAS = ["candidato", "origen", "tipo", "encuadre", "zona", "bloque", "split", "mes_t1", "mes_t2",
            "x_min", "y_max", "x", "y", "lon", "lat", "area_px"]
FRACCION = (0.20, 0.30)   # negativos difíciles / pares de train y val (159): unos 30 a 50


def juntar_candidatos(backtesting, manuales):
    """Una tabla con los candidatos de las dos ideas; `candidato` es "bt_<lugar>" o "man_<id_galeria>"."""
    bt = backtesting.assign(candidato="bt_" + backtesting["lugar"].astype(str), origen="backtesting",
                            tipo="detección del modelo")
    man = manuales.assign(candidato="man_" + manuales["id_galeria"].astype(str), origen="manual")
    return pd.concat([bt[COLUMNAS], man[COLUMNAS]], ignore_index=True)


def filas_indice(elegidos, responsable, existentes=()):
    """
    Candidatos elegidos → filas del índice de pares (columnas COLUMNAS_INDICE_PARES), validadas y con
    locacion_id = -1. id = <encuadre>_hn_<T2>, con un sufijo si se repite (o si ya está en `existentes`).
    """
    usados = set(existentes)
    filas = []
    for r in elegidos.itertuples():
        base = f"{r.encuadre}_hn_{r.mes_t2}"
        id_par, n = base, 1
        while id_par in usados:
            n += 1
            id_par = f"{base}_{n}"
        usados.add(id_par)
        filas.append(dict(id=id_par, encuadre=r.encuadre, locacion_id=-1, zona=r.zona, bloque=int(r.bloque),
                          split=r.split, mes_t1=r.mes_t1, mes_t2=r.mes_t2, x_min=int(r.x_min),
                          y_max=int(r.y_max), crs=CRS, validada=True,
                          nota=f"negativo difícil ({r.origen}, {r.tipo}; {r.candidato})",
                          responsable=responsable))
    return pd.DataFrame(filas, columns=COLUMNAS_INDICE_PARES)


def controlar(indice_nuevo, indice_pares):
    """Errores que impiden subir los pares: test, ids repetidos o un par igual a uno que ya existe."""
    errores = []
    if not indice_nuevo["split"].isin(["train", "val"]).all():
        errores.append("hay pares fuera de train y val")
    if indice_nuevo["id"].duplicated().any():
        errores.append("hay ids repetidos")
    if indice_nuevo["id"].isin(indice_pares["id"]).any():
        errores.append("algún id ya está en indice_pares.csv")
    clave = ["encuadre", "mes_t1", "mes_t2"]
    if len(indice_nuevo.merge(indice_pares[clave], on=clave)):
        errores.append("algún par (encuadre, T1, T2) ya está en indice_pares.csv")
    return errores


def rango_objetivo(n_train_val=159, fraccion=FRACCION):
    """Cuántos negativos difíciles sumar: entre el 20 y el 30 % de los pares de train y val."""
    return int(np.floor(n_train_val * fraccion[0])), int(np.ceil(n_train_val * fraccion[1]))
