import numpy as np
import pandas as pd
import pytest

from vmseg.backtesting import (
    anticipacion, capturadas, casos_backtesting, deteccion, detecciones_sin_registro, evaluar_casos, filtrar_casos,
    meses_validos, objetos_predichos, par_del_mes, primera_deteccion, resumen,
)
from vmseg.recorte import LOCACION, PILETA

# una predicción de 100 × 100 píxeles (1 km) con la esquina superior izquierda en (0, 1000)
X_MIN, Y_MAX = 0.0, 1000.0


def _vacia(n=100):
    return np.zeros((n, n), dtype=np.uint8)


def _centro(fila, col):
    """Coordenadas (m) del centro de un píxel."""
    return X_MIN + (col + 0.5) * 10, Y_MAX - (fila + 0.5) * 10


# ---------------------------------------------------------------- meses

def test_par_del_mes():
    assert par_del_mes("2021-07") == ("2021-01", "2021-07")
    assert par_del_mes("2020-03") == ("2019-09", "2020-03")
    assert par_del_mes("2020-03", separacion=3) == ("2019-12", "2020-03")


def test_anticipacion():
    assert anticipacion("2021-03", "2021-06-15") == 3       # detectada 3 meses antes
    assert anticipacion("2021-06", "2021-06-01") == 0       # el mismo mes: a tiempo
    assert anticipacion("2021-08", "2021-06-20") == -2      # 2 meses tarde


def test_meses_validos_mira_las_dos_imagenes_del_par():
    meses = [str(m) for m in pd.period_range("2019-01", "2019-12", freq="M")]
    nublado = [m == "2019-02" for m in meses]
    idx = pd.DataFrame(dict(zona="anelo", mes=meses, nublado=nublado))
    v = meses_validos(idx).set_index("mes")["valido"]
    assert not v["2019-06"]                 # su T1 sería 2018-12, que no existe
    assert v["2019-07"]                     # (2019-01, 2019-07)
    assert not v["2019-08"]                 # su T1 (2019-02) está nublado
    assert v["2019-09"]
    idx.loc[idx["mes"] == "2019-10", "nublado"] = True
    v = meses_validos(idx).set_index("mes")["valido"]
    assert not v["2019-10"]                 # su T2 está nublado


# ---------------------------------------------------------------- una predicción

def test_locacion_y_pileta_son_un_solo_objeto():
    pred = _vacia()
    pred[40:60, 40:60] = LOCACION
    pred[45:55, 45:55] = PILETA
    _, n = objetos_predichos(pred)
    assert n == 1


def test_capturada_adentro_y_con_margen_de_50_m():
    pred = _vacia()
    pred[40:60, 40:60] = LOCACION                 # de x = 400 a 600 m
    y = Y_MAX - 500
    xs = [500, 640, 660, 300]                     # adentro, a 40 m, a 60 m y a 100 m del borde
    assert capturadas(pred, X_MIN, Y_MAX, xs, [y] * 4).tolist() == [True, True, False, False]


def test_capturada_por_una_pileta_en_el_centro():
    pred = _vacia()
    pred[40:60, 40:60] = LOCACION
    pred[45:55, 45:55] = PILETA                   # el centro de la locación es pileta
    assert capturadas(pred, X_MIN, Y_MAX, [500], [500]).tolist() == [True]


def test_capturada_fuera_de_la_imagen_cerca_del_borde():
    pred = _vacia()
    pred[40:60, 95:100] = LOCACION                # toca el borde derecho (x = 1000 m)
    xs = [1030, 1080]                             # 30 m y 80 m afuera de la imagen
    assert capturadas(pred, X_MIN, Y_MAX, xs, [500, 500]).tolist() == [True, False]


def test_sin_prediccion_no_captura_nada():
    assert not capturadas(_vacia(), X_MIN, Y_MAX, [500], [500]).any()


def test_detecciones_sin_registro():
    pred = _vacia()
    pred[10:20, 10:20] = LOCACION                 # con un pozo a 30 m
    pred[70:80, 70:80] = LOCACION                 # sin pozos cerca
    pred[40:50, 90:100] = LOCACION                # con un pozo afuera de la imagen, a 20 m
    pozo_cerca = (X_MIN + 230, Y_MAX - 150)       # 30 m a la derecha del primer objeto
    pozo_afuera = (1020, Y_MAX - 450)
    pozo_lejos = (X_MIN + 500, Y_MAX - 500)
    pozos = [pozo_cerca, pozo_afuera, pozo_lejos]
    sin = detecciones_sin_registro(pred, X_MIN, Y_MAX, [p[0] for p in pozos], [p[1] for p in pozos])
    assert len(sin) == 1
    fila = sin.iloc[0]
    assert fila["area_px"] == 100
    assert fila["x"] == pytest.approx(750) and fila["y"] == pytest.approx(Y_MAX - 750)


def test_detecciones_sin_registro_vacia():
    assert detecciones_sin_registro(_vacia(), X_MIN, Y_MAX, [500], [500]).empty


# ---------------------------------------------------------------- serie de meses

MESES = [str(m) for m in pd.period_range("2021-01", "2021-12", freq="M")]


def _serie(capturados, no_validos=()):
    cap = [m in capturados for m in MESES]
    val = [m not in no_validos for m in MESES]
    return MESES, cap, val


def test_primera_deteccion_pide_dos_meses_seguidos():
    assert primera_deteccion(*_serie({"2021-03", "2021-05", "2021-06", "2021-07"})) == "2021-05"


def test_deteccion_devuelve_inicio_y_confirmacion():
    assert deteccion(*_serie({"2021-05", "2021-06", "2021-07"})) == ("2021-05", "2021-06")
    # con un mes nublado en el medio, la confirmación llega un mes más tarde
    assert deteccion(*_serie({"2021-05", "2021-07"}, no_validos={"2021-06"})) == ("2021-05", "2021-07")
    assert deteccion(*_serie(set())) == (None, None)


def test_un_mes_suelto_no_alcanza_pero_con_n_1_si():
    assert primera_deteccion(*_serie({"2021-03"})) is None
    assert primera_deteccion(*_serie({"2021-03"}), n=1) == "2021-03"


def test_un_mes_no_valido_no_corta_la_racha():
    # capturada en 03 y 05; 04 nublado: la racha sigue y empieza en 03
    assert primera_deteccion(*_serie({"2021-03", "2021-05"}, no_validos={"2021-04"})) == "2021-03"


def test_un_mes_no_valido_tampoco_cuenta():
    # capturada solo en 03; 04 nublado, 05 sin captura: no hay dos meses válidos seguidos
    assert primera_deteccion(*_serie({"2021-03"}, no_validos={"2021-04"})) is None


def test_un_hueco_de_mas_de_dos_meses_corta_la_racha():
    nublados = {"2021-04", "2021-05", "2021-06"}
    assert primera_deteccion(*_serie({"2021-03", "2021-07"}, no_validos=nublados)) is None
    assert primera_deteccion(*_serie({"2021-03", "2021-06"}, no_validos={"2021-04", "2021-05"})) == "2021-03"


# ---------------------------------------------------------------- casos

def _casos():
    return pd.DataFrame(dict(
        locacion_id=[1, 2, 3, 4],
        zona=["anelo", "anelo", "anelo", "externa"],
        fecha_primer_pozo=["2021-08-10", "2021-03-01", "2021-06-01", "2021-09-01"],
    ))


def _capturas():
    filas = []
    detectada_desde = {1: "2021-05", 2: "2021-05", 3: None, 4: "2021-09"}
    for loc, desde in detectada_desde.items():
        for m in MESES:
            filas.append(dict(locacion_id=loc, mes=m, capturada=desde is not None and m >= desde))
    # la locación 4 cae en dos encuadres: en el segundo no se captura nunca
    filas += [dict(locacion_id=4, mes=m, capturada=False) for m in MESES]
    return pd.DataFrame(filas)


def _validos():
    return pd.DataFrame([dict(zona=z, mes=m, valido=True) for z in ["anelo", "externa"] for m in MESES])


def test_evaluar_casos():
    r = evaluar_casos(_casos(), _capturas(), _validos()).set_index("locacion_id")
    assert r.loc[1, "primera_deteccion"] == "2021-05" and r.loc[1, "anticipacion"] == 3
    assert r.loc[1, "estado"] == "a tiempo"
    assert r.loc[1, "confirmacion"] == "2021-06" and r.loc[1, "anticipacion_confirmada"] == 2
    assert r.loc[2, "anticipacion"] == -2 and r.loc[2, "estado"] == "tarde"
    assert r.loc[3, "estado"] == "nunca" and np.isnan(r.loc[3, "anticipacion"])
    assert r.loc[4, "anticipacion"] == 0 and r.loc[4, "estado"] == "a tiempo"    # cuenta si la captura un encuadre


def test_mes_sin_fila_de_validez_cuenta_como_no_valido():
    validos = _validos()
    validos = validos[~((validos["zona"] == "anelo") & (validos["mes"] == "2021-06"))]
    r = evaluar_casos(_casos(), _capturas(), validos).set_index("locacion_id")
    assert r.loc[1, "primera_deteccion"] == "2021-05"      # 05 y 07 válidos, 06 se saltea


def test_resumen_por_zona():
    r = evaluar_casos(_casos(), _capturas(), _validos())
    s = resumen(r).set_index("zona")
    assert s.loc["anelo", "locaciones"] == 3
    assert s.loc["anelo", "a_tiempo_pct"] == pytest.approx(100 / 3)
    assert s.loc["anelo", "tarde_pct"] == pytest.approx(100 / 3)
    assert s.loc["anelo", "nunca_pct"] == pytest.approx(100 / 3)
    assert s.loc["anelo", "mediana_anticipacion"] == pytest.approx(0.5)            # mediana de 3 y −2
    assert s.loc["anelo", "mediana_anticipacion_confirmada"] == pytest.approx(-0.5)  # mediana de 2 y −3
    assert s.loc["anelo", "al_menos_1_mes_pct"] == pytest.approx(100 / 3)
    assert s.loc["externa", "al_menos_1_mes_pct"] == 0                            # detectada el mismo mes
    assert s.loc["externa", "a_tiempo_pct"] == 100


def test_filtrar_casos():
    loc = pd.DataFrame(dict(
        locacion_id=[1, 2, 3, 4, 5, 6],
        split=["test_anelo", "test_externo", "train", "test_anelo", "test_anelo", "test_externo"],
        fecha_primer_pozo=["2020-01-01", "2023-12-31", "2021-01-01", "2019-06-30", "2022-01-01", "2021-05-01"],
        correccion=["", "", "", "", "preexistente", "misma_locacion"],
    ))
    casos = filtrar_casos(loc)
    assert casos["locacion_id"].tolist() == [1, 2]
    assert casos["zona"].tolist() == ["anelo", "externa"]


def test_casos_del_padron():
    casos = casos_backtesting()
    assert set(casos["zona"]) == {"anelo", "externa"}
    assert pd.to_datetime(casos["fecha_primer_pozo"]).min() >= pd.Timestamp("2019-07-01")
    assert (casos["correccion"].fillna("") == "").all()
    assert {"x", "y"} <= set(casos.columns)


# ---------------------------------------------------------------- correr sobre la serie (#26)

def test_meses_backtesting():
    from vmseg.backtesting import meses_backtesting
    m = meses_backtesting()
    assert m[0] == "2019-07" and m[-1] == "2023-12" and len(m) == 54
    t = meses_backtesting(paso=3)
    assert t[:3] == ["2019-07", "2019-10", "2020-01"] and len(t) == 18


def test_preparar_entrada_normaliza_y_apila():
    from vmseg.backtesting import preparar_entrada
    t1 = np.full((6, 4, 4), 0.2, dtype=np.float32)
    t2 = np.full((6, 4, 4), 0.4, dtype=np.float32)
    t2[:, 0, 0] = np.nan
    info = dict(bandas=[0, 1, 2, 3, 4, 5], indices=False, mean=[0.2] * 6, std=[0.1] * 6)
    x = preparar_entrada(t1, t2, info)
    assert x.shape == (12, 4, 4)
    assert np.allclose(x[:6], 0) and np.allclose(x[6:, 1, 1], 2)
    assert np.all(x[6:, 0, 0] == 0)                    # sin dato → la media


def test_analizar_mes_junta_encuadres():
    from vmseg.backtesting import analizar_mes
    encuadres = pd.DataFrame(dict(encuadre=["a", "b"], x_min=[0.0, 1000.0], y_max=[1000.0, 1000.0]))
    p1, p2 = _vacia(), _vacia()
    p1[40:60, 40:60] = LOCACION                        # captura la locación 1 (en el encuadre a)
    p2[10:20, 10:20] = LOCACION                        # mancha sin pozo en el encuadre b
    casos = pd.DataFrame(dict(locacion_id=[1, 2], x=[500.0, 1500.0], y=[500.0, 500.0]))
    pozos = pd.DataFrame(dict(x=[500.0], y=[500.0]))
    cap, det = analizar_mes("2021-03", np.stack([p1, p2]), encuadres, casos, pozos)
    assert cap["capturada"].tolist() == [True, False] and (cap["mes"] == "2021-03").all()
    assert len(det) == 1 and det.iloc[0]["encuadre"] == "b"


def test_agrupar_detecciones():
    from vmseg.backtesting import agrupar_detecciones
    det = pd.DataFrame(dict(
        mes=["2021-01", "2021-01", "2021-02", "2021-03", "2021-02"],
        encuadre=["a", "b", "a", "a", "c"],
        objeto=1, area_px=[10, 12, 15, 20, 5],
        x=[100.0, 130.0, 160.0, 220.0, 5000.0],          # las 4 primeras se encadenan a < 100 m
        y=[100.0, 100.0, 100.0, 100.0, 5000.0],
    ))
    g = agrupar_detecciones(det)
    assert len(g) == 2
    primero = g.iloc[0]
    assert primero["meses"] == 3 and primero["primer_mes"] == "2021-01" and primero["ultimo_mes"] == "2021-03"
    assert primero["area_max_px"] == 20


def test_meses_validos_antes():
    from vmseg.backtesting import meses_validos_antes
    casos = pd.DataFrame(dict(locacion_id=[1], zona=["anelo"], fecha_primer_pozo=["2021-06-15"]))
    validos = _validos()
    validos.loc[validos["mes"].isin(["2021-04", "2021-05"]), "valido"] = False
    assert meses_validos_antes(casos, validos).tolist() == [4]          # 2021-01 a 2021-06, menos 2 nublados


def test_muestra_para_revisar_es_al_azar_y_reproducible():
    from vmseg.backtesting import muestra_para_revisar
    lugares = pd.DataFrame(dict(lugar=range(100)))
    a, b = muestra_para_revisar(lugares), muestra_para_revisar(lugares)
    assert len(a) == 20 and a["lugar"].tolist() == b["lugar"].tolist()
    assert a["lugar"].tolist() != list(range(20))
    assert len(muestra_para_revisar(lugares.head(5))) == 5
