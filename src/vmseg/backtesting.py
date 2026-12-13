"""
Criterios del backtesting (issue #18). Definiciones en GLOSSARY.md y README.md, «Métricas».

El backtesting corre el modelo sobre el par (m − 6, m) de las imágenes mensuales para cada mes m
y mira, para cada locación nueva de los dos test, cuándo la detecta por primera vez. Este módulo
tiene las reglas; correr el modelo sobre la serie mensual es el #26.

- **Objeto predicho:** componente conexo de los píxeles predichos como locación **o** pileta,
  tomadas juntas (así una pileta pintada en el centro de una locación no impide capturarla).
- **Locación capturada:** el centro de la locación del padrón queda adentro de un objeto predicho
  agrandado 50 m.
- **Mes válido:** el par (m − 6, m) no tiene ninguna de sus dos imágenes nublada.
- **Primera detección:** el primero de N meses válidos seguidos (N = 2) con la locación capturada.
  Los meses no válidos se saltean sin cortar la racha, salvo un hueco de más de 2 meses.
- **Anticipación:** meses entre la primera detección y el inicio de perforación del primer pozo;
  negativa si la detección llega tarde. También se informa contada desde la confirmación (el mes en
  que se completa la racha), que es cuando un usuario real recibiría la alerta.
- **Detección sin registro:** objeto predicho que no tiene ninguna boca de pozo del padrón completo
  (cualquier formación y fecha) a menos de 50 m.

Las coordenadas van en metros del CRS de las imágenes (EPSG:32719); una predicción es una máscara
(H, W) con su esquina superior izquierda (x_min, y_max), como los recortes.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from vmseg.metricas import CONECTIVIDAD
from vmseg.recorte import LOCACION, PILETA, RESOLUCION

SEPARACION = 6        # meses entre las dos imágenes del par del backtesting
MARGEN = 50           # m alrededor de cada objeto predicho
N_SEGUIDOS = 2        # meses válidos seguidos con la locación capturada
HUECO_MAX = 2         # meses no válidos seguidos que no cortan la racha
DESDE_NUEVAS, HASTA_NUEVAS = "2019-07-01", "2023-12-31"
SPLITS_BACKTESTING = ("test_anelo", "test_externo")
ZONA_DE_SPLIT = {"test_anelo": "anelo", "test_externo": "externa"}


# ---------------------------------------------------------------- meses

def par_del_mes(mes, separacion=SEPARACION):
    """(mes_t1, mes_t2) del par cuya predicción es la del mes `mes` ('2021-07' → ('2021-01', '2021-07'))."""
    m = pd.Period(mes, freq="M")
    return str(m - separacion), str(m)


def meses_validos(indice_imagenes, separacion=SEPARACION):
    """
    Qué meses tienen una predicción válida, por zona: los dos meses del par (m − separacion, m) existen
    en el índice de imágenes y ninguno está `nublado`. Los `pocas_despejadas` se usan igual.

    indice_imagenes: DataFrame de data/indice_imagenes.csv (zona, mes, nublado, ...).
    Devuelve un DataFrame con zona, mes y valido (bool).
    """
    filas = []
    for zona, idx in indice_imagenes.groupby("zona"):
        nublado = dict(zip(idx["mes"], idx["nublado"].astype(bool)))
        for mes in sorted(nublado):
            t1, t2 = par_del_mes(mes, separacion)
            valido = t1 in nublado and not nublado[t1] and not nublado[t2]
            filas.append(dict(zona=zona, mes=mes, valido=valido))
    return pd.DataFrame(filas, columns=["zona", "mes", "valido"])


def anticipacion(mes_deteccion, fecha_primer_pozo):
    """Meses entre la primera detección y el inicio de perforación (negativa si la detección es posterior)."""
    return (pd.Period(fecha_primer_pozo, freq="M") - pd.Period(mes_deteccion, freq="M")).n


# ---------------------------------------------------------------- una predicción

def objetos_predichos(pred):
    """Componentes conexos de locación o pileta (juntas). Devuelve (etiquetas, n): 0 = fondo, 1..n = objetos."""
    return ndimage.label(np.isin(pred, (LOCACION, PILETA)), structure=CONECTIVIDAD)


def _disco(radio_px):
    r = int(np.ceil(radio_px))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= radio_px ** 2


def _pixeles(xs, ys, x_min, y_max, resolucion):
    """Fila y columna (enteras) de cada punto; pueden caer fuera de la imagen."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    cols = np.floor((xs - x_min) / resolucion).astype(int)
    filas = np.floor((y_max - ys) / resolucion).astype(int)
    return filas, cols


def _cerca(mascara, margen, resolucion):
    """
    La máscara agrandada `margen` metros, con un borde extra de ese mismo ancho alrededor de la imagen:
    un punto fuera de la imagen pero a menos de `margen` de un objeto del borde también cuenta.
    Devuelve (agrandada, r): r = píxeles de borde agregados de cada lado.
    """
    radio = margen / resolucion
    r = int(np.ceil(radio))
    con_borde = np.pad(np.asarray(mascara, dtype=bool), r)
    return ndimage.binary_dilation(con_borde, structure=_disco(radio)), r


def capturadas(pred, x_min, y_max, xs, ys, margen=MARGEN, resolucion=RESOLUCION):
    """
    Para cada punto (xs, ys), True si queda adentro de un objeto predicho agrandado `margen` metros.
    Agrandar la unión de los objetos es lo mismo que agrandar cada uno.
    """
    agrandada, r = _cerca(np.isin(pred, (LOCACION, PILETA)), margen, resolucion)
    filas, cols = _pixeles(xs, ys, x_min, y_max, resolucion)
    filas, cols = filas + r, cols + r
    adentro = (filas >= 0) & (filas < agrandada.shape[0]) & (cols >= 0) & (cols < agrandada.shape[1])
    res = np.zeros(len(filas), dtype=bool)
    res[adentro] = agrandada[filas[adentro], cols[adentro]]
    return res


def detecciones_sin_registro(pred, x_min, y_max, pozos_x, pozos_y, margen=MARGEN, resolucion=RESOLUCION):
    """
    Objetos predichos sin ninguna boca de pozo a menos de `margen` metros. Los pozos son los del padrón
    completo (cualquier formación y fecha, incluidos los posteriores a 2023): una detección de una
    locación que se perfora después es una alerta temprana, no un error.

    Devuelve un DataFrame con una fila por objeto sin registro: objeto, area_px y x, y del centroide (m).
    """
    etiquetas, n = objetos_predichos(pred)
    columnas = ["objeto", "area_px", "x", "y"]
    if n == 0:
        return pd.DataFrame(columns=columnas)

    # pozos como píxeles de una imagen con borde, agrandados `margen`
    h, w = etiquetas.shape
    radio = margen / resolucion
    r = int(np.ceil(radio))
    con_pozo = np.zeros((h + 2 * r, w + 2 * r), dtype=bool)
    filas, cols = _pixeles(pozos_x, pozos_y, x_min, y_max, resolucion)
    filas, cols = filas + r, cols + r
    adentro = (filas >= 0) & (filas < con_pozo.shape[0]) & (cols >= 0) & (cols < con_pozo.shape[1])
    con_pozo[filas[adentro], cols[adentro]] = True
    cerca_de_pozo = ndimage.binary_dilation(con_pozo, structure=_disco(radio))[r:r + h, r:r + w]

    con_registro = set(np.unique(etiquetas[cerca_de_pozo & (etiquetas > 0)]))
    filas_obj = []
    for objeto in range(1, n + 1):
        if objeto in con_registro:
            continue
        fy, fx = np.nonzero(etiquetas == objeto)
        filas_obj.append(dict(objeto=objeto, area_px=len(fy),
                              x=x_min + (fx.mean() + 0.5) * resolucion,
                              y=y_max - (fy.mean() + 0.5) * resolucion))
    return pd.DataFrame(filas_obj, columns=columnas)


# ---------------------------------------------------------------- serie de meses

def deteccion(meses, capturada, valido, n=N_SEGUIDOS, hueco_max=HUECO_MAX):
    """
    Primera racha de `n` meses válidos seguidos con la locación capturada. Devuelve (inicio, confirmacion):
    el primer mes de la racha y el mes en que se completa (el n-ésimo), o (None, None).

    La primera detección es el inicio. La confirmación es cuando un usuario real recibiría la alerta,
    porque recién ahí sabe que no fue una mancha suelta.
    meses: meses en orden; capturada y valido: un bool por mes. Un mes no válido no cuenta ni corta la
    racha, salvo que haya más de `hueco_max` seguidos. Un mes válido sin captura la corta.
    """
    racha, hueco = [], 0
    for mes, cap, val in zip(meses, capturada, valido):
        if not val:
            hueco += 1
            if hueco > hueco_max:
                racha = []
            continue
        hueco = 0
        if cap:
            racha.append(mes)
            if len(racha) >= n:
                return racha[0], racha[-1]
        else:
            racha = []
    return None, None


def primera_deteccion(meses, capturada, valido, n=N_SEGUIDOS, hueco_max=HUECO_MAX):
    """Primer mes de la primera racha de `n` meses válidos seguidos con la locación capturada, o None (ver `deteccion`)."""
    return deteccion(meses, capturada, valido, n, hueco_max)[0]


def evaluar_casos(casos, capturas, validos, n=N_SEGUIDOS, hueco_max=HUECO_MAX):
    """
    Primera detección y anticipación de cada locación.

    casos: una fila por locación, con locacion_id, zona y fecha_primer_pozo (ver `casos_backtesting`).
    capturas: locacion_id, mes y capturada. Si una locación cae en varios encuadres puede tener varias
        filas por mes: cuenta como capturada si lo está en alguno.
    validos: zona, mes y valido (ver `meses_validos`). Un mes que falta cuenta como no válido.

    Devuelve `casos` con primera_deteccion, anticipacion (meses, NaN si nunca), estado ("a tiempo" si
    anticipación ≥ 0, "tarde" o "nunca"), confirmacion y anticipacion_confirmada (la del mes en que se
    completa la racha: la que tendría un usuario real).
    """
    cap = capturas.groupby(["locacion_id", "mes"])["capturada"].any()
    val = validos.set_index(["zona", "mes"])["valido"]
    meses = sorted(set(capturas["mes"]))

    filas = []
    for caso in casos.itertuples():
        serie_cap = [bool(cap.get((caso.locacion_id, m), False)) for m in meses]
        serie_val = [bool(val.get((caso.zona, m), False)) for m in meses]
        inicio, confirmacion = deteccion(meses, serie_cap, serie_val, n, hueco_max)
        ant = np.nan if inicio is None else anticipacion(inicio, caso.fecha_primer_pozo)
        ant_conf = np.nan if confirmacion is None else anticipacion(confirmacion, caso.fecha_primer_pozo)
        estado = "nunca" if inicio is None else ("a tiempo" if ant >= 0 else "tarde")
        filas.append(dict(primera_deteccion=inicio, anticipacion=ant, estado=estado,
                          confirmacion=confirmacion, anticipacion_confirmada=ant_conf))
    return pd.concat([casos.reset_index(drop=True), pd.DataFrame(filas)], axis=1)


def meses_validos_antes(casos, validos, meses=SEPARACION):
    """
    Para cada caso, cuántos de los `meses` meses anteriores al inicio de perforación (incluido el mes del
    inicio) tienen predicción válida. Es el equivalente a las imágenes desactualizadas de Ramachandran
    et al. (2024): una locación "nunca" o "tarde" con 0 o 1 meses válidos antes de perforar se perdió por
    falta de imágenes (nubes), no por el modelo.
    """
    val = validos.set_index(["zona", "mes"])["valido"]
    cuenta = []
    for caso in casos.itertuples():
        fin = pd.Period(caso.fecha_primer_pozo, freq="M")
        ventana = [str(fin - k) for k in range(meses)]
        cuenta.append(sum(bool(val.get((caso.zona, m), False)) for m in ventana))
    return np.array(cuenta, dtype=int)


def muestra_para_revisar(lugares, n=20, semilla=42):
    """
    Muestra al azar de `n` detecciones sin registro para revisar a ojo (#22), como la muestra aleatoria con
    que Ramachandran et al. estiman qué fracción de sus detecciones nuevas son locaciones reales. Al azar
    y no las más persistentes: así la fracción que se encuentre vale para todas.
    """
    if len(lugares) <= n:
        return lugares.reset_index(drop=True)
    return lugares.sample(n=n, random_state=semilla).reset_index(drop=True)


def resumen(resultado):
    """
    Por zona: cantidad de locaciones, % detectadas a tiempo, tarde y nunca, % detectadas con al menos
    1 mes de anticipación, y mediana de la anticipación sobre todas las detectadas (incluidas las tardías,
    con anticipación negativa), también contada desde la confirmación.
    """
    filas = []
    for zona, r in resultado.groupby("zona"):
        total = len(r)
        detectadas = r["anticipacion"].dropna()
        confirmadas = r["anticipacion_confirmada"].dropna() if "anticipacion_confirmada" in r else pd.Series(dtype=float)
        filas.append(dict(
            zona=zona, locaciones=total,
            a_tiempo_pct=100 * (r["estado"] == "a tiempo").mean(),
            tarde_pct=100 * (r["estado"] == "tarde").mean(),
            nunca_pct=100 * (r["estado"] == "nunca").mean(),
            al_menos_1_mes_pct=100 * (r["anticipacion"] >= 1).mean(),
            mediana_anticipacion=detectadas.median() if len(detectadas) else np.nan,
            mediana_anticipacion_confirmada=confirmadas.median() if len(confirmadas) else np.nan,
        ))
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- casos

def filtrar_casos(loc):
    """
    Locaciones del backtesting: nuevas (primer pozo entre julio de 2019 y diciembre de 2023), de
    `test_anelo` o `test_externo` (nunca de train ni val, que el modelo ya vio) y sin corrección
    (sin las preexistentes ni las que son parte de otra). Agrega la columna zona.
    """
    fecha = pd.to_datetime(loc["fecha_primer_pozo"])
    correccion = loc["correccion"].fillna("") if "correccion" in loc else ""
    elegidas = (loc["split"].isin(SPLITS_BACKTESTING) & fecha.between(DESDE_NUEVAS, HASTA_NUEVAS)
                & (correccion == ""))
    casos = loc[elegidas].copy()
    casos["zona"] = casos["split"].map(ZONA_DE_SPLIT)
    return casos.reset_index(drop=True)


def casos_backtesting(ruta=None):
    """Los casos del padrón (data/locaciones_vaca_muerta.geojson), con x, y en metros del CRS de las imágenes."""
    import geopandas as gpd

    from vmseg.armar_pares import RUTA_LOCACIONES
    from vmseg.recorte import CRS

    loc = gpd.read_file(ruta or RUTA_LOCACIONES).to_crs(CRS)
    loc["x"], loc["y"] = loc.geometry.x, loc.geometry.y
    loc["fecha_primer_pozo"] = pd.to_datetime(loc["fecha_primer_pozo"]).dt.strftime("%Y-%m-%d")
    return filtrar_casos(pd.DataFrame(loc.drop(columns="geometry")))


# ---------------------------------------------------------------- correr el modelo sobre la serie (#26)

def meses_backtesting(desde="2019-07", hasta="2023-12", paso=1):
    """Meses m del backtesting. paso=3 es trimestral."""
    return [str(m) for m in pd.period_range(desde, hasta, freq="M")][::paso]


def encuadres_backtesting(zona, splits=SPLITS_BACKTESTING):
    """Encuadres de los bloques de una zona cuyo split está en `splits` (por defecto, los de test)."""
    from vmseg.encuadres import encuadres

    e = encuadres(zona)
    return e[e["split"].isin(splits)].reset_index(drop=True)


def leer_encuadres(ruta, encuadres):
    """Recortes (6, 256, 256) de reflectancia de cada encuadre en una imagen mensual (sin dato = NaN)."""
    import rasterio

    from vmseg.generar_pares import a_reflectancia, leer_recorte

    with rasterio.open(ruta) as src:
        return [a_reflectancia(leer_recorte(src, e.x_min, e.y_max)) for e in encuadres.itertuples()]


def preparar_entrada(t1, t2, info):
    """
    T1 y T2 de un encuadre → entrada del modelo (canales de T1 y después los de T2), igual que
    ParesDataset: bandas e índices de final.json, normalización con la media y el desvío de entrenamiento
    y los NaN en 0 (la media).
    """
    from vmseg.dataset_pares import preparar_fecha

    mean = np.asarray(info["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(info["std"], dtype=np.float32)[:, None, None]
    fechas = [(preparar_fecha(f, list(info["bandas"]), info["indices"]) - mean) / std for f in (t1, t2)]
    return np.nan_to_num(np.concatenate(fechas), nan=0.0).astype(np.float32)


def predecir(model, entradas, device="cpu", batch=16):
    """Predicción (clase por píxel, uint8) de cada entrada, de a `batch`."""
    import torch

    preds = []
    with torch.no_grad():
        for i in range(0, len(entradas), batch):
            x = torch.from_numpy(np.stack(entradas[i:i + batch])).to(device)
            preds.append(model(x).argmax(dim=1).cpu().numpy().astype(np.uint8))
    return np.concatenate(preds) if preds else np.zeros((0, 0, 0), np.uint8)


def analizar_mes(mes, preds, encuadres, casos, pozos, margen=MARGEN):
    """
    Las predicciones de un mes (una por encuadre, en el orden de `encuadres`) →
    capturas: una fila por caso (locacion_id, mes, capturada; capturada si lo está en algún encuadre) y
    detecciones: los objetos sin registro de cada encuadre (mes, encuadre, objeto, area_px, x, y).
    """
    cap = np.zeros(len(casos), dtype=bool)
    det = []
    for pred, e in zip(preds, encuadres.itertuples()):
        if len(casos):
            cap |= capturadas(pred, e.x_min, e.y_max, casos["x"], casos["y"], margen)
        d = detecciones_sin_registro(pred, e.x_min, e.y_max, pozos["x"], pozos["y"], margen)
        if len(d):
            det.append(d.assign(mes=mes, encuadre=e.encuadre))
    capturas = pd.DataFrame(dict(locacion_id=casos["locacion_id"].values, mes=mes, capturada=cap))
    columnas = ["mes", "encuadre", "objeto", "area_px", "x", "y"]
    detecciones = pd.concat(det)[columnas] if det else pd.DataFrame(columns=columnas)
    return capturas, detecciones


def etiquetar_lugares(detecciones, distancia=100):
    """
    Copia de las detecciones (sin índice) con una columna `lugar`: dos detecciones a menos de
    `distancia` m (entre centroides) son el mismo lugar, y se encadena.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    d = detecciones.reset_index(drop=True).copy()
    if len(d) == 0:
        return d.assign(lugar=pd.Series(dtype=int))
    puntos = d[["x", "y"]].to_numpy(dtype=float)
    pares = np.array(sorted(cKDTree(puntos).query_pairs(distancia)), dtype=int).reshape(-1, 2)
    n = len(d)
    grafo = coo_matrix((np.ones(len(pares)), (pares[:, 0], pares[:, 1])), shape=(n, n))
    _, lugar = connected_components(grafo, directed=False)
    d["lugar"] = lugar
    return d


def agrupar_detecciones(detecciones, distancia=100):
    """
    Junta las detecciones sin registro que son el mismo lugar: la misma mancha aparece en encuadres
    solapados y en varios meses seguidos. Dos detecciones a menos de `distancia` m (entre centroides)
    son el mismo lugar, y se encadena.

    Devuelve una fila por lugar: lugar, x, y (promedio), primer_mes, ultimo_mes, meses (cuántos meses
    distintos aparece) y area_max_px, ordenadas por meses de mayor a menor (las más persistentes primero:
    las que más vale la pena revisar a ojo, #22).
    """
    columnas = ["lugar", "x", "y", "primer_mes", "ultimo_mes", "meses", "area_max_px"]
    if len(detecciones) == 0:
        return pd.DataFrame(columns=columnas)
    d = etiquetar_lugares(detecciones, distancia)
    g = d.groupby("lugar").agg(x=("x", "mean"), y=("y", "mean"), primer_mes=("mes", "min"),
                               ultimo_mes=("mes", "max"), meses=("mes", "nunique"),
                               area_max_px=("area_px", "max")).reset_index()
    return g.sort_values(["meses", "area_max_px"], ascending=False).reset_index(drop=True)[columnas]


def a_lon_lat(x, y):
    """Metros del CRS de las imágenes → (lon, lat), para abrir un lugar en Google Earth o QGIS."""
    from rasterio.warp import transform

    from vmseg.recorte import CRS

    lon, lat = transform(CRS, "EPSG:4326", list(x), list(y))
    return np.asarray(lon), np.asarray(lat)
