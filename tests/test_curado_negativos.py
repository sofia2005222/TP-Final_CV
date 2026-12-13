import pandas as pd

from vmseg.curado_negativos import controlar, filas_indice, juntar_candidatos, rango_objetivo
from vmseg.par import COLUMNAS_INDICE_PARES


def _bt():
    return pd.DataFrame(dict(lugar=[7], encuadre=["anelo_b04_e1"], zona="anelo", bloque=[4], split=["train"],
                             mes_t1=["2020-01"], mes_t2=["2020-07"], area_px=[90], meses_detectado=[3],
                             x=[1.0], y=[2.0], lon=[-68.7], lat=[-38.3], x_min=[100], y_max=[200],
                             origen="backtesting"))


def _man():
    return pd.DataFrame(dict(id_galeria=[930], tipo=["rio"], mes=["2020-12"], lugar=[1],
                             encuadre=["anelo_b01_e4"], zona="anelo", bloque=[1], split=["val"],
                             mes_t1=["2020-06"], mes_t2=["2020-12"], area_px=[348], meses_detectado=[1],
                             x=[3.0], y=[4.0], lon=[-68.8], lat=[-38.4], x_min=[300], y_max=[400],
                             origen="manual", tipo_automatico=["suelo claro"]))


def test_juntar_y_filas():
    c = juntar_candidatos(_bt(), _man())
    assert list(c["candidato"]) == ["bt_7", "man_930"]
    assert list(c["origen"]) == ["backtesting", "manual"]
    f = filas_indice(c, "bian")
    assert list(f.columns) == COLUMNAS_INDICE_PARES
    assert list(f["id"]) == ["anelo_b04_e1_hn_2020-07", "anelo_b01_e4_hn_2020-12"]
    assert f["validada"].all() and (f["locacion_id"] == -1).all()
    assert "rio" in f.iloc[1]["nota"] and "man_930" in f.iloc[1]["nota"]


def test_ids_repetidos_llevan_sufijo():
    c = juntar_candidatos(pd.concat([_bt(), _bt().assign(lugar=8)]), _man().iloc[:0])
    f = filas_indice(c, "bian", existentes={"anelo_b04_e1_hn_2020-07"})
    assert list(f["id"]) == ["anelo_b04_e1_hn_2020-07_2", "anelo_b04_e1_hn_2020-07_3"]


def test_controlar():
    c = juntar_candidatos(_bt(), _man())
    f = filas_indice(c, "bian")
    existente = f.iloc[[0]].assign(id="otro")
    assert controlar(f, existente) == ["algún par (encuadre, T1, T2) ya está en indice_pares.csv"]
    assert controlar(f.assign(split="test_anelo"), f.iloc[:0]) == ["hay pares fuera de train y val"]
    assert controlar(f, f.iloc[:0]) == []


def test_rango_objetivo():
    assert rango_objetivo() == (31, 48)
