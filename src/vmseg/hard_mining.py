"""
Hard mining, idea 2 (#62): candidatos a negativos difíciles desde las detecciones sin registro.

Se corre el modelo final mes a mes, como en el backtesting, pero sobre los encuadres de los bloques de
`train` y `val` de Añelo (nunca `test_anelo` ni la zona externa, para no filtrar datos del test). Lo que
marca lejos de todo pozo es una falsa alarma o una locación sin registrar: el curado (#64) decide cuál.

Reglas de este módulo:

- **Lejos de pozos:** se descartan los lugares a menos de `DISTANCIA_POZO` m de cualquier pozo del padrón
  completo (cualquier formación y fecha).
- **Un par por lugar:** de las detecciones del lugar se elige el encuadre que lo deja más lejos del borde
  y, en ese encuadre, el mes con el objeto más grande como T2, con T1 = T2 − 6 (el par en que el modelo
  se equivocó). Se descartan los meses en que T1 o T2 son inválidos y los que tienen un pozo que
  empieza a perforarse cerca del encuadre entre T1 y 6 meses después de T2: con la misma regla que los
  negativos del dataset (`armar_pares.meses_t1_posibles`), ese par tendría una locación nueva.
"""
import pandas as pd

from vmseg.armar_pares import APARECE_ANTES, LADO, MARGEN_NEGATIVOS, margen
from vmseg.backtesting import SEPARACION, etiquetar_lugares

SPLITS_HARD_MINING = ("train", "val")
DISTANCIA_POZO = 100   # m
DISTANCIA_LUGAR = 100  # m entre centroides para que dos detecciones sean el mismo lugar
COLUMNAS = ["lugar", "encuadre", "zona", "bloque", "split", "mes_t1", "mes_t2", "area_px", "meses_detectado",
            "x", "y", "lon", "lat", "x_min", "y_max", "origen"]


def encuadres_hard_mining(encuadres):
    """Encuadres de train y val de Añelo."""
    e = encuadres[(encuadres["zona"] == "anelo") & encuadres["split"].isin(SPLITS_HARD_MINING)]
    return e.reset_index(drop=True)


def distancia_al_pozo(x, y, pozos):
    """Distancia (m) de cada punto al pozo más cercano."""
    from scipy.spatial import cKDTree

    arbol = cKDTree(pozos[["x", "y"]].to_numpy(dtype=float))
    return arbol.query(pd.DataFrame(dict(x=x, y=y)).to_numpy(dtype=float))[0]


def pozo_nuevo(encuadre, t1, t2, pozos, aparece=APARECE_ANTES, margen_m=MARGEN_NEGATIVOS):
    """
    True si algún pozo a `margen_m` del encuadre empieza a perforarse después de T1 y hasta `aparece`
    meses después de T2 (o no tiene fecha): su locación podría verse en T2 y no en T1.
    """
    x0, y1 = encuadre["x_min"] - margen_m, encuadre["y_max"] + margen_m
    x1, y0 = encuadre["x_min"] + LADO + margen_m, encuadre["y_max"] - LADO - margen_m
    cerca = pozos[pozos["x"].between(x0, x1) & pozos["y"].between(y0, y1)]
    if cerca["mes"].isna().any():
        return True
    t1, t2 = pd.Period(t1, freq="M"), pd.Period(t2, freq="M")
    return any(t1 < m <= t2 + aparece for m in cerca["mes"])


def elegir_par(detecciones_lugar, encuadres, pozos, invalidos, separacion=SEPARACION):
    """
    Encuadre, T1 y T2 para un lugar (ver el docstring del módulo), o None si ningún mes sirve.

    detecciones_lugar: mes, encuadre, area_px, x, y de cada detección del lugar.
    encuadres: los de train y val, indexables por nombre de encuadre.
    """
    x, y = detecciones_lugar["x"].mean(), detecciones_lugar["y"].mean()
    candidatos = encuadres.set_index("encuadre").loc[detecciones_lugar["encuadre"].unique()].reset_index()
    candidatos = candidatos.assign(margen=margen(x, y, candidatos).values)
    for e in candidatos.sort_values("margen", ascending=False).itertuples():
        en_este = detecciones_lugar[detecciones_lugar["encuadre"] == e.encuadre]
        for d in en_este.sort_values(["area_px", "mes"], ascending=[False, True]).itertuples():
            t2 = pd.Period(d.mes, freq="M")
            t1 = t2 - separacion
            if str(t1) in invalidos or str(t2) in invalidos:
                continue
            if pozo_nuevo(e._asdict(), t1, t2, pozos):
                continue
            return dict(encuadre=e.encuadre, zona=e.zona, bloque=e.bloque, split=e.split,
                        mes_t1=str(t1), mes_t2=str(t2), area_px=int(d.area_px), x_min=e.x_min, y_max=e.y_max)
    return None


def candidatos(detecciones, encuadres, pozos, invalidos, distancia_pozo=DISTANCIA_POZO,
               distancia_lugar=DISTANCIA_LUGAR, origen="backtesting"):
    """
    Una fila por lugar candidato (columnas COLUMNAS).

    detecciones: salida de `backtesting.analizar_mes` juntada para todos los meses (mes, encuadre, objeto,
    area_px, x, y). pozos: x, y y mes de inicio de perforación (`armar_pares.pozos_todos`). invalidos:
    meses que no sirven como T1 o T2.
    """
    from vmseg.backtesting import a_lon_lat

    if len(detecciones) == 0:
        return pd.DataFrame(columns=COLUMNAS)
    d = etiquetar_lugares(detecciones, distancia_lugar)
    filas = []
    for lugar, g in d.groupby("lugar"):
        x, y = g["x"].mean(), g["y"].mean()
        if distancia_al_pozo([x], [y], pozos)[0] < distancia_pozo:
            continue
        par = elegir_par(g, encuadres, pozos, invalidos)
        if par is None:
            continue
        lon, lat = (float(v[0]) for v in a_lon_lat([x], [y]))
        filas.append(dict(lugar=int(lugar), x=x, y=y, lon=lon, lat=lat, meses_detectado=g["mes"].nunique(),
                          origen=origen, **par))
    c = pd.DataFrame(filas, columns=COLUMNAS)
    return c.sort_values(["meses_detectado", "area_px"], ascending=False).reset_index(drop=True)
