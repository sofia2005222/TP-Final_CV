import numpy as np
import pandas as pd

from vmseg.hard_mining import (COLUMNAS, candidatos_negativos, distancia_a_pozos, distancia_al_borde,
                               por_bloque)

# dos encuadres de train que se solapan, uno de val y uno de test (2560 m de lado)
ENCUADRES = pd.DataFrame(dict(
    encuadre=["a", "b", "v", "t"], zona="anelo", bloque=[1, 1, 5, 9],
    split=["train", "train", "val", "test_anelo"],
    x_min=[0, 1280, 10000, 20000], y_max=[2560, 2560, 2560, 2560]))
SIN_POZOS = pd.DataFrame(dict(x=[], y=[]))


def det(mes, encuadre, x, y, area=100):
    return dict(mes=mes, encuadre=encuadre, objeto=1, area_px=area, x=x, y=y)


def test_distancia_al_borde():
    # centro del encuadre: 128 px; a 10 m del borde izquierdo: 1 px; afuera: negativo
    assert distancia_al_borde(1280, 1280, 0, 2560) == 128
    assert distancia_al_borde(10, 1280, 0, 2560) == 1
    assert distancia_al_borde(-10, 1280, 0, 2560) < 0


def test_distancia_a_pozos():
    d = distancia_a_pozos([0, 300], [0, 400], [0], [0])
    assert np.allclose(d, [0, 500])
    assert np.isinf(distancia_a_pozos([0], [0], [], [])).all()


def test_sin_detecciones():
    c = candidatos_negativos(pd.DataFrame(columns=["mes", "encuadre", "objeto", "area_px", "x", "y"]),
                             ENCUADRES, SIN_POZOS)
    assert len(c) == 0 and list(c.columns) == COLUMNAS


def test_solo_train_y_val():
    d = pd.DataFrame([det("2020-03", "a", 1000, 1000), det("2020-03", "v", 11000, 1000),
                      det("2020-03", "t", 21000, 1000)])
    c = candidatos_negativos(d, ENCUADRES, SIN_POZOS)
    assert set(c["split"]) == {"train", "val"}
    assert "t" not in set(c["encuadre"])


def test_mismo_lugar_en_varios_meses_y_encuadres_es_un_candidato():
    # la misma mancha en dos meses y en los dos encuadres solapados
    d = pd.DataFrame([det("2020-03", "a", 2000, 1280, area=50), det("2020-04", "a", 2010, 1280, area=120),
                      det("2020-04", "b", 2010, 1280, area=120), det("2020-05", "b", 2005, 1285, area=80)])
    c = candidatos_negativos(d, ENCUADRES, SIN_POZOS)
    assert len(c) == 1
    r = c.iloc[0]
    # T2 = mes de mayor área, T1 = seis meses antes
    assert (r["mes_t2"], r["mes_t1"]) == ("2020-04", "2019-10")
    # en "a" queda a 56 px del borde derecho; en "b", a 73 px del izquierdo: se elige "b"
    assert r["encuadre"] == "b"
    assert r["meses"] == 3 and r["area_px"] == 120
    assert (r["primer_mes"], r["ultimo_mes"]) == ("2020-03", "2020-05")
    assert r["origen"] == "backtesting"


def test_descarta_lugares_cerca_de_un_pozo():
    d = pd.DataFrame([det("2020-03", "a", 1000, 1000), det("2020-03", "a", 2000, 2000)])
    pozos = pd.DataFrame(dict(x=[1050], y=[1000]))     # a 50 m del primero
    c = candidatos_negativos(d, ENCUADRES, pozos)
    assert len(c) == 1
    assert c.iloc[0]["x"] == 2000
    assert c.iloc[0]["dist_pozo_m"] >= 100


def test_por_bloque():
    d = pd.DataFrame([det("2020-03", "a", 500, 500), det("2020-03", "a", 1500, 1500),
                      det("2020-03", "v", 11000, 1000)])
    t = por_bloque(candidatos_negativos(d, ENCUADRES, SIN_POZOS))
    assert dict(zip(t["bloque"], t["candidatos"])) == {1: 2, 5: 1}
