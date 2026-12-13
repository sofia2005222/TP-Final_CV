"""
Línea de base sin aprendizaje: reglas físicas multiespectrales sobre el cambio entre T1 y T2.

Sirve para ver cuánto del desempeño de la red viene de lo que aprende (forma, tamaño, contexto) y no
solo de que una locación es un píxel que cambió. Se arma lo más competitiva posible: usa las seis
bandas, sus umbrales se eligen con los mismos pares que la red usa para entrenar y recibe el mismo
post-procesamiento (morfología y filtro de tamaño mínimo).

Un píxel se marca como locación si:

- **se aclaró:** el brillo visible (promedio de B2, B3 y B4) sube más que `brillo`;
- **perdió vegetación:** el NDVI baja más que `ndvi` (ΔNDVI < −`ndvi`);
- **cambió el suelo:** ΔBSI cumple `bsi` = (signo, umbral). En la estepa de Añelo el ripio de la
  locación hace **bajar** el BSI (es más claro en el visible que en el SWIR), así que se busca también
  el signo en vez de imponer "sube el BSI";
- **no es nieve:** NDSI en T2 ≤ `ndsi` (la nieve tiene NDSI > 0,4; las locaciones, < −0,07);
- **no es agua:** NDWI en T2 ≤ `ndwi` (el agua tiene NDWI > 0; las locaciones, < −0,15).

La nieve y el agua se filtran con el valor en T2 y no con el cambio, porque el NDSI y el NDWI también
suben cuando aparece una locación. Después: apertura y cierre morfológicos de 3 × 3 y descarte de los
objetos de menos de `minimo` píxeles.

Cualquier umbral en None desactiva su regla.
"""
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from scipy import ndimage

from vmseg.metricas import objetos
from vmseg.recorte import BANDAS, LOCACION, SIN_ETIQUETA

B2, B3, B4, B8, B11 = (BANDAS.index(b) for b in ("B2", "B3", "B4", "B8", "B11"))
EPS = 1e-6
MINIMO_PX = 50   # el mismo filtro que la red (resultados/errores/errores.md, «Filtro de tamaño mínimo»)
CUADRADO = np.ones((3, 3), dtype=bool)   # no redondea las esquinas de un rectángulo


@dataclass(frozen=True)
class Reglas:
    brillo: float | None = 0.05
    ndvi: float | None = 0.03
    bsi: tuple | None = None        # ("<", u): ΔBSI < −u; (">", u): ΔBSI > u
    ndsi: float | None = 0.0
    ndwi: float | None = 0.0
    morfologia: bool = True
    minimo: int = MINIMO_PX

    def como_dict(self):
        d = asdict(self)
        d["bsi"] = None if self.bsi is None else f"{self.bsi[0]}{self.bsi[1]}"
        return d


def _nd(a, b):
    return (a - b) / (a + b + EPS)


def indices(img):
    """Brillo visible, NDVI, BSI, NDSI y NDWI de una fecha (6, H, W) en reflectancia."""
    azul, verde, rojo, nir, swir = img[B2], img[B3], img[B4], img[B8], img[B11]
    return {
        "brillo": (azul + verde + rojo) / 3,
        "ndvi": _nd(nir, rojo),
        "bsi": _nd(swir + rojo, nir + azul),
        "ndsi": _nd(verde, swir),
        "ndwi": _nd(verde, nir),
    }


def variables(t1, t2):
    """Lo que usan las reglas: el cambio de brillo, NDVI y BSI, y el NDSI y NDWI de T2. NaN → 0 (no marca)."""
    i1, i2 = indices(t1), indices(t2)
    v = {f"d{k}": i2[k] - i1[k] for k in ("brillo", "ndvi", "bsi")}
    v.update(ndsi_t2=i2["ndsi"], ndwi_t2=i2["ndwi"])
    sin_dato = np.isnan(t1).any(axis=0) | np.isnan(t2).any(axis=0)
    return {k: np.where(sin_dato, np.nan, x) for k, x in v.items()}


def filtrar_chicos(marca, minimo):
    """Saca los objetos de menos de `minimo` píxeles (vecindad de 8, como las métricas)."""
    if not minimo:
        return marca.astype(np.uint8)
    et, n = objetos(marca, 1)
    area = np.bincount(et.ravel(), minlength=n + 1)
    quedan = area >= minimo
    quedan[0] = False
    return quedan[et].astype(np.uint8)


def predecir(v, reglas):
    """Máscara 0/1 de locación a partir de las variables de un par (`variables`)."""
    with np.errstate(invalid="ignore"):
        marca = ~np.isnan(v["dbrillo"])
        if reglas.brillo is not None:
            marca &= v["dbrillo"] > reglas.brillo
        if reglas.ndvi is not None:
            marca &= v["dndvi"] < -reglas.ndvi
        if reglas.bsi is not None:
            signo, u = reglas.bsi
            marca &= v["dbsi"] < -u if signo == "<" else v["dbsi"] > u
        if reglas.ndsi is not None:
            marca &= ~(v["ndsi_t2"] > reglas.ndsi)
        if reglas.ndwi is not None:
            marca &= ~(v["ndwi_t2"] > reglas.ndwi)
    if reglas.morfologia:
        marca = ndimage.binary_opening(marca, CUADRADO)
        marca = ndimage.binary_closing(marca, CUADRADO)
    return filtrar_chicos(marca, reglas.minimo)


def interseccion_union(real, pred):
    """Píxeles de locación en la intersección y en la unión, sin contar los sin etiqueta."""
    valido = real != SIN_ETIQUETA
    r, p = (real == LOCACION) & valido, (pred == LOCACION) & valido
    return int((r & p).sum()), int((r | p).sum())


def grilla(brillo, ndvi, bsi, ndsi, ndwi):
    """Todas las combinaciones de umbrales (cada argumento es una lista de valores, None incluido)."""
    return [Reglas(*c) for c in product(brillo, ndvi, bsi, ndsi, ndwi)]


def elegir(inter_union, ids):
    """
    Índice de la combinación con más IoU de locación sobre los pares `ids`.

    inter_union: array (pares, combinaciones, 2) con intersección y unión de cada par y combinación;
    ids: posiciones de los pares a usar. Devuelve (mejor, iou de cada combinación).
    """
    suma = inter_union[ids].sum(axis=0)
    iou = suma[:, 0] / np.maximum(suma[:, 1], 1)
    return int(np.argmax(iou)), iou
