import numpy as np

from vmseg.linea_base import Reglas, elegir, filtrar_chicos, grilla, interseccion_union, predecir, variables
from vmseg.recorte import SIN_ETIQUETA

# reflectancia típica (B2, B3, B4, B8, B11, B12)
SUELO = np.array([0.08, 0.11, 0.14, 0.20, 0.28, 0.22])
RIPIO = np.array([0.20, 0.24, 0.27, 0.30, 0.33, 0.30])     # más claro; BSI más bajo que el suelo
NIEVE = np.array([0.60, 0.62, 0.63, 0.60, 0.15, 0.10])
AGUA = np.array([0.06, 0.07, 0.05, 0.03, 0.01, 0.01])


def _fecha(n=64, **parches):
    img = np.repeat(SUELO[:, None, None], n * n, axis=1).reshape(6, n, n).astype(np.float32)
    for refl, (y, x, lado) in parches.values():
        img[:, y:y + lado, x:x + lado] = refl[:, None, None]
    return img


def test_marca_la_locacion_y_no_la_nieve_ni_el_agua():
    t1 = _fecha()
    t2 = _fecha(loc=(RIPIO, (5, 5, 12)), nieve=(NIEVE, (30, 30, 12)), agua=(AGUA, (5, 40, 12)))
    pred = predecir(variables(t1, t2), Reglas(brillo=0.05, ndvi=0.03, bsi=None, ndsi=0.0, ndwi=0.0, minimo=50))
    assert pred[5:17, 5:17].all()
    assert pred.sum() == 144


def test_sin_filtros_marca_la_nieve():
    t1, t2 = _fecha(), _fecha(nieve=(NIEVE, (30, 30, 12)))
    pred = predecir(variables(t1, t2), Reglas(brillo=0.05, ndvi=None, ndsi=None, ndwi=None))
    assert pred[30:42, 30:42].all()


def test_el_ripio_baja_el_bsi():
    v = variables(_fecha(), _fecha(loc=(RIPIO, (5, 5, 12))))
    assert (v["dbsi"][5:17, 5:17] < 0).all()
    pred_sube = predecir(v, Reglas(brillo=None, ndvi=None, bsi=(">", 0.0), ndsi=None, ndwi=None))
    pred_baja = predecir(v, Reglas(brillo=None, ndvi=None, bsi=("<", 0.0), ndsi=None, ndwi=None))
    assert pred_sube.sum() == 0 and pred_baja.sum() == 144


def test_filtro_de_tamano_y_morfologia():
    marca = np.zeros((30, 30), dtype=bool)
    marca[2:10, 2:10] = True      # 64 px: queda
    marca[20:25, 20:25] = True    # 25 px: sale
    assert filtrar_chicos(marca, 50).sum() == 64
    t1 = _fecha(32)
    t2 = _fecha(32, punto=(RIPIO, (20, 20, 1)), loc=(RIPIO, (2, 2, 10)))
    pred = predecir(variables(t1, t2), Reglas(brillo=0.05, ndvi=None, minimo=0))
    assert pred[20, 20] == 0 and pred[2:12, 2:12].all()   # la apertura saca el píxel suelto


def test_nan_no_marca():
    t1, t2 = _fecha(), _fecha(loc=(RIPIO, (5, 5, 12)))
    t2[:, 5:17, 5:17] = np.nan
    assert predecir(variables(t1, t2), Reglas(brillo=0.05, ndvi=None)).sum() == 0


def test_interseccion_union_ignora_sin_etiqueta():
    real = np.zeros((4, 4), dtype=np.uint8)
    real[0, :2] = 1
    real[3, 3] = SIN_ETIQUETA
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, 1:3] = 1
    pred[3, 3] = 1
    assert interseccion_union(real, pred) == (1, 3)


def test_elegir_suma_sobre_los_pares():
    # 2 pares × 2 combinaciones: la 1 gana en el par 0, la 0 gana sumando los dos
    iu = np.array([[[1, 10], [5, 10]], [[9, 10], [0, 10]]])
    assert elegir(iu, [0])[0] == 1
    assert elegir(iu, [0, 1])[0] == 0
    assert len(grilla([0.1, None], [0.03], [None], [0.0], [0.0, None])) == 4
