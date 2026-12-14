import numpy as np

from vmseg.comparar_modelos import comparar_test, conteos_por_par, dif_pareada, filtrar, iou_total


def _caso(n=6, s=32):
    reales = np.zeros((n, s, s), np.uint8)
    reales[: n // 2, 5:15, 5:15] = 1                  # la mitad con una locación
    actual = reales.copy()
    actual[n // 2:, 20:30, 20:30] = 1                 # falsas alarmas de 100 px en los pares sin locación
    actual[0, 0:3, 0:3] = 1                            # y una chica de 9 px
    nuevo = reales.copy()                              # el nuevo no tiene falsas alarmas
    return reales, actual, nuevo


def test_iou_y_conteos():
    reales, actual, nuevo = _caso()
    assert iou_total(conteos_por_par(reales, nuevo)) == 1
    c = conteos_por_par(reales, actual)
    assert c[:, 1].sum() == 3 * 100 + 9 and c[:, 2].sum() == 0


def test_filtrar_saca_las_chicas():
    reales, actual, _ = _caso()
    f = filtrar(actual, 50)
    assert f[0, 0:3, 0:3].sum() == 0 and f[3, 20:30, 20:30].all()


def test_dif_pareada_positiva_y_significativa():
    reales, actual, nuevo = _caso(n=40)
    d, inf, sup = dif_pareada(conteos_por_par(reales, nuevo), conteos_por_par(reales, actual), b=300)
    assert d > 0 and inf > 0


def test_comparar_test():
    reales, actual, nuevo = _caso(n=40)
    ids = [f"p{i}" for i in range(len(reales))]
    res = {("a", "t"): dict(ids=ids, reales=reales, preds=actual), ("n", "t"): dict(ids=ids, reales=reales, preds=nuevo)}
    m, d = comparar_test(res, {"a": "actual", "n": "nuevo"}, ["t"], minimo=50)
    assert len(m) == 4 and len(d) == 2
    sin_filtro = m[m["filtro"] == "no"].set_index("modelo")
    assert sin_filtro.loc["actual", "fp"] == 21 and sin_filtro.loc["nuevo", "fp"] == 0
    assert sin_filtro.loc["actual", "px_en_pares_sin_locacion"] == 20 * 100
    assert d["significativa"].all()
