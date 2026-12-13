import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from vmseg.ventanas import leer_con_margen, pesos, posiciones, predecir_ventanas, recortar_centro


def test_pesos():
    w = pesos(256)
    assert w.shape == (256, 256)
    assert w.min() > 0 and w[127:129, 127:129].min() > 0.99
    assert w[0, 0] < 1e-3


def test_posiciones_cubren_todo():
    assert posiciones(512, 256, 128) == [0, 128, 256]
    assert posiciones(256, 256, 128) == [0]
    assert posiciones(300, 256, 128) == [0, 44]


def test_cada_pixel_del_centro_queda_en_el_medio_de_alguna_ventana():
    # el peso máximo que recibe cada píxel del encuadre original es alto: ninguno queda solo en un borde
    w = pesos(256)
    mejor = np.zeros((512, 512))
    for f in posiciones(512):
        for c in posiciones(512):
            mejor[f:f + 256, c:c + 256] = np.maximum(mejor[f:f + 256, c:c + 256], w)
    assert recortar_centro(mejor).min() > 0.49


def test_un_modelo_que_no_depende_del_contexto_da_lo_mismo():
    # si el modelo predice píxel a píxel, promediar ventanas no cambia nada
    rng = np.random.default_rng(0)
    x = rng.random((2, 512, 512)).astype(np.float32)
    prob = predecir_ventanas(lambda v: v[:, 0] * 0.5 + v[:, 1] * 0.25, x)
    assert np.allclose(prob, x[0] * 0.5 + x[1] * 0.25, atol=1e-5)


def test_promedia_con_mas_peso_en_el_centro_de_cada_ventana():
    # modelo que devuelve 1 en la ventana de la esquina superior izquierda y 0 en las demás
    x = np.zeros((1, 512, 512), dtype=np.float32)
    x[0, 0, 0] = 1   # marca la ventana (0, 0)
    prob = predecir_ventanas(lambda v: np.ones((len(v), 256, 256)) * v[:, 0, :1, :1], x)
    assert prob[127, 127] > 0.9          # centro de la ventana (0, 0): manda ella
    assert prob[255, 255] < 0.01         # borde de esa ventana y centro de la (128, 128)


def test_leer_con_margen(tmp_path):
    datos = (np.arange(6 * 40 * 40).reshape(6, 40, 40) % 9000 + 1).astype(np.uint16)
    ruta = tmp_path / "mes.tif"
    with rasterio.open(ruta, "w", driver="GTiff", width=40, height=40, count=6, dtype="uint16",
                       crs="EPSG:32719", transform=from_origin(1000, 2000, 10, 10)) as dst:
        dst.write(datos)
    # encuadre de 10 px con esquina en el píxel (fila 5, col 5) y 3 px de margen
    img = leer_con_margen(ruta, 1050, 1950, margen=3, tamano=10)
    assert img.shape == (6, 16, 16)
    assert np.allclose(recortar_centro(img, 3), datos[:, 5:15, 5:15] / 10000)
    # cerca del borde de la imagen, lo de afuera queda NaN
    afuera = leer_con_margen(ruta, 1000, 2000, margen=3, tamano=10)
    assert np.isnan(afuera[:, :3]).all() and not np.isnan(afuera[:, 3:, 3:]).any()
