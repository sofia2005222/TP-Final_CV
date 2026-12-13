import pandas as pd
import pytest

from vmseg.hard_mining import candidatos, distancia_al_pozo, elegir_par, encuadres_hard_mining, pozo_nuevo

# dos encuadres de 2560 m que se solapan a la mitad; las coordenadas son de la zona de Añelo (UTM 19S)
X0, Y0 = 510000.0, 5760000.0
ENCUADRES = pd.DataFrame([
    dict(encuadre="anelo_b00_e0", zona="anelo", bloque=0, split="train", x_min=X0, y_max=Y0),
    dict(encuadre="anelo_b00_e1", zona="anelo", bloque=0, split="train", x_min=X0 + 1280, y_max=Y0),
    dict(encuadre="anelo_b03_e0", zona="anelo", bloque=3, split="test_anelo", x_min=X0, y_max=Y0),
    dict(encuadre="externa_b00_e0", zona="externa", bloque=0, split="test_externo", x_min=X0, y_max=Y0),
])
LEJOS = pd.DataFrame(dict(x=[X0 + 20000], y=[Y0 + 20000], mes=[pd.Period("2015-01", freq="M")]))


def _det(mes, encuadre, area, x, y):
    return dict(mes=mes, encuadre=encuadre, objeto=1, area_px=area, x=x, y=y)


def test_solo_train_y_val_de_anelo():
    assert set(encuadres_hard_mining(ENCUADRES)["encuadre"]) == {"anelo_b00_e0", "anelo_b00_e1"}


def test_distancia_al_pozo():
    pozos = pd.DataFrame(dict(x=[0.0, 100.0], y=[0.0, 0.0]))
    assert distancia_al_pozo([30.0, 100.0], [40.0, 0.0], pozos) == pytest.approx([50.0, 0.0])


def test_pozo_nuevo_mira_desde_t1_hasta_seis_meses_despues_de_t2():
    e = ENCUADRES.iloc[0]
    pozos = pd.DataFrame(dict(x=[X0 + 100], y=[Y0 - 100], mes=[pd.Period("2021-12", freq="M")]))
    assert pozo_nuevo(e, "2021-01", "2021-07", pozos)        # 2021-12 ≤ 2021-07 + 6
    assert not pozo_nuevo(e, "2021-01", "2021-05", pozos)    # 2021-12 > 2021-05 + 6
    assert not pozo_nuevo(e, "2022-01", "2022-07", pozos)    # ya estaba en T1
    sin_fecha = pozos.assign(mes=[pd.NaT])
    assert pozo_nuevo(e, "2022-01", "2022-07", sin_fecha)


def test_elegir_par_prefiere_el_encuadre_centrado_y_el_objeto_mas_grande():
    x, y = X0 + 1280 + 1280, Y0 - 1280      # centro del encuadre e1, en el borde derecho de e0
    det = pd.DataFrame([_det("2021-07", "anelo_b00_e0", 500, x, y), _det("2021-08", "anelo_b00_e1", 80, x, y),
                        _det("2021-09", "anelo_b00_e1", 120, x, y)])
    par = elegir_par(det, encuadres_hard_mining(ENCUADRES), LEJOS, invalidos=set())
    assert (par["encuadre"], par["mes_t1"], par["mes_t2"], par["area_px"]) == ("anelo_b00_e1", "2021-03", "2021-09", 120)
    # si T1 de ese mes es inválido, pasa al siguiente objeto
    par = elegir_par(det, encuadres_hard_mining(ENCUADRES), LEJOS, invalidos={"2021-03"})
    assert par["mes_t2"] == "2021-08"


def test_candidatos_saca_los_cercanos_a_un_pozo_y_agrupa_por_lugar():
    a = (X0 + 500, Y0 - 500)
    b = (X0 + 2000, Y0 - 2000)
    det = pd.DataFrame([_det("2021-07", "anelo_b00_e0", 100, *a), _det("2021-08", "anelo_b00_e0", 90, a[0] + 20, a[1]),
                        _det("2021-07", "anelo_b00_e0", 100, *b)])
    pozos = pd.concat([LEJOS, pd.DataFrame(dict(x=[b[0] + 60], y=[b[1]], mes=[pd.Period("2015-01", freq="M")]))])
    c = candidatos(det, encuadres_hard_mining(ENCUADRES), pozos, invalidos=set())
    assert len(c) == 1
    assert c.loc[0, "meses_detectado"] == 2 and c.loc[0, "mes_t2"] == "2021-07" and c.loc[0, "origen"] == "backtesting"
    assert -69.5 < c.loc[0, "lon"] < -68 and -39 < c.loc[0, "lat"] < -38
