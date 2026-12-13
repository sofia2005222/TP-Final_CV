"""
Predicción con ventanas superpuestas (#67), para los errores de borde del recorte (tipo A de
resultados/errores/errores.md).

Una locación cortada por el borde del encuadre se ve a medias: el modelo no tiene su forma ni el camino
y la marca más chica o no la marca. Acá cada encuadre se predice con contexto:

1. Se lee de las imágenes mensuales el encuadre con `MARGEN` píxeles más de cada lado, en T1 y T2.
2. Se predice con ventanas de `TAMANO` px que se solapan cada `PASO` px.
3. Las probabilidades de cada píxel se promedian con pesos que bajan hacia el borde de cada ventana
   (`pesos`): manda la ventana en la que el píxel queda más al centro.
4. Se recorta el resultado al encuadre original.

Con MARGEN = PASO = TAMANO / 2 cada píxel del encuadre queda en el centro de alguna ventana. No hace
falta reentrenar.
"""
import numpy as np

from vmseg.recorte import RESOLUCION, TAMANO

MARGEN = 128   # px de contexto de cada lado
PASO = 128     # px entre ventanas


def pesos(tamano=TAMANO):
    """
    Peso de cada píxel de una ventana (tamano × tamano): sen(π (i + ½) / n) en cada eje, 1 en el centro y
    casi 0 (nunca 0) en el borde.
    """
    w = np.sin(np.pi * (np.arange(tamano) + 0.5) / tamano)
    return np.outer(w, w).astype(np.float32)


def posiciones(total, tamano=TAMANO, paso=PASO):
    """Inicios de las ventanas a lo largo de un eje de `total` px; la última termina justo en el borde."""
    if total <= tamano:
        return [0]
    inicios = list(range(0, total - tamano + 1, paso))
    if inicios[-1] != total - tamano:
        inicios.append(total - tamano)
    return inicios


def predecir_ventanas(prob_locacion, x, tamano=TAMANO, paso=PASO, batch=9):
    """
    Probabilidad de locación (H, W) de una entrada (canales, H, W) ya preparada para el modelo,
    promediando ventanas superpuestas.

    prob_locacion: función que recibe un array (n, canales, tamano, tamano) y devuelve (n, tamano, tamano)
    con la probabilidad de locación de cada ventana.
    """
    _, alto, ancho = x.shape
    w = pesos(tamano)
    suma = np.zeros((alto, ancho), dtype=np.float32)
    peso = np.zeros((alto, ancho), dtype=np.float32)
    esquinas = [(f, c) for f in posiciones(alto, tamano, paso) for c in posiciones(ancho, tamano, paso)]
    for i in range(0, len(esquinas), batch):
        grupo = esquinas[i:i + batch]
        probs = prob_locacion(np.stack([x[:, f:f + tamano, c:c + tamano] for f, c in grupo]))
        for (f, c), p in zip(grupo, probs):
            suma[f:f + tamano, c:c + tamano] += p * w
            peso[f:f + tamano, c:c + tamano] += w
    return suma / peso


def recortar_centro(a, margen=MARGEN):
    """Saca `margen` px de cada lado de las dos últimas dimensiones."""
    return a[..., margen:a.shape[-2] - margen, margen:a.shape[-1] - margen]


def leer_con_margen(ruta, x_min, y_max, margen=MARGEN, tamano=TAMANO):
    """
    Reflectancia (6, tamano + 2·margen, ídem) del encuadre con esquina (x_min, y_max) y `margen` px de
    contexto de cada lado, leída de una imagen mensual. Lo que cae fuera de la imagen queda NaN.
    """
    import rasterio

    from vmseg.generar_pares import a_reflectancia, leer_recorte

    d = margen * RESOLUCION
    with rasterio.open(ruta) as src:
        return a_reflectancia(leer_recorte(src, x_min - d, y_max + d, tamano + 2 * margen))
