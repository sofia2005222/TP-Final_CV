import numpy as np
import pandas as pd
from rasterio.transform import from_origin

from vmseg.negativos_manuales import (candidatos_manuales, clases_de_cambio, elegidos_a_csv, manchas,
                                      zona_permitida)

T = from_origin(1000, 5000, 10, 10)   # esquina (1000, 5000), 10 m por píxel


def fondo(h=60, w=60):
    """Estepa: reflectancias típicas (B2, B3, B4, B8, B11, B12)."""
    v = np.array([0.08, 0.10, 0.12, 0.20, 0.25, 0.22], dtype=np.float32)
    return np.broadcast_to(v[:, None, None], (6, h, w)).copy()


def test_clases_nieve_agua_y_suelo_claro():
    t1, t2 = fondo(), fondo()
    t2[:, 5:15, 5:15] = np.array([0.6, 0.6, 0.6, 0.55, 0.1, 0.08])[:, None, None]     # nieve
    t2[:, 20:30, 20:30] = np.array([0.06, 0.09, 0.06, 0.03, 0.02, 0.01])[:, None, None]  # agua
    t2[:, 40:50, 40:50] = np.array([0.20, 0.22, 0.24, 0.28, 0.30, 0.27])[:, None, None]  # suelo claro
    c = clases_de_cambio(t1, t2)
    assert (c[5:15, 5:15] == 1).all() and (c[20:30, 20:30] == 2).all() and (c[40:50, 40:50] == 3).all()
    assert c[0, 0] == 0
    t2[:, 0, 0] = np.nan
    assert clases_de_cambio(t1, t2)[0, 0] == 0


def test_zona_permitida():
    e = pd.DataFrame(dict(x_min=[1000], y_max=[5000]))
    p = zona_permitida((60, 60), T, e, lado=20)
    assert p[:20, :20].all() and not p[20:, :].any() and not p[:, 20:].any()


def test_manchas_tipo_area_y_permitido():
    clase = np.zeros((60, 60), dtype=np.uint8)
    clase[5:15, 5:15] = 1          # 100 px de nieve, dentro
    clase[40:42, 40:42] = 3        # 4 px: muy chica
    clase[30:40, 50:60] = 3        # fuera de la zona permitida
    permitido = np.zeros((60, 60), dtype=bool)
    permitido[:, :45] = True
    d = manchas(clase, permitido, T, "2020-07", min_px=10)
    assert len(d) == 1
    r = d.iloc[0]
    assert r["tipo"] == "nieve" and r["area_px"] == 100
    assert np.isclose(r["x"], 1000 + 10 * 10) and np.isclose(r["y"], 5000 - 10 * 10)


def test_candidatos_un_lugar_por_mancha_y_descartes():
    enc = pd.DataFrame(dict(encuadre=["a"], zona="anelo", bloque=[4], split=["train"],
                            x_min=[0], y_max=[2560]))
    det = pd.DataFrame(dict(mes=["2020-07", "2020-08", "2021-03", "2021-05"],
                            tipo=["nieve", "nieve", "suelo claro", "agua"],
                            area_px=[80, 120, 60, 50],
                            x=[1000, 1010, 2000, 500], y=[1000, 1000, 2000, 500]))
    # un pozo viejo a 50 m del suelo claro; un candidato de #62 a 50 m del agua
    pozos = pd.DataFrame(dict(x=[2050], y=[2000], mes=[pd.Period("2010-01", freq="M")]))
    c62 = pd.DataFrame(dict(x=[550], y=[500]))
    c = candidatos_manuales(det, enc, pozos, invalidos=set(), candidatos_62=c62)
    assert len(c) == 1
    r = c.iloc[0]
    assert r["tipo"] == "nieve" and r["meses_detectado"] == 2 and r["area_px"] == 120
    assert (r["mes_t1"], r["mes_t2"], r["mes"]) == ("2020-02", "2020-08", "2020-08")
    assert r["encuadre"] == "a" and r["origen"] == "manual"

    # si T2 es un mes inválido, usa la otra mancha del lugar
    c = candidatos_manuales(det, enc, pozos, invalidos={"2020-08"}, candidatos_62=c62)
    assert c.iloc[0]["mes_t2"] == "2020-07"

    out = elegidos_a_csv(c, {0: "salitral"})
    assert out.iloc[0]["tipo"] == "salitral" and out.iloc[0]["tipo_automatico"] == "nieve"
    assert out.iloc[0]["id_galeria"] == 0


def test_pozo_nuevo_cerca_descarta():
    enc = pd.DataFrame(dict(encuadre=["a"], zona="anelo", bloque=[4], split=["train"],
                            x_min=[0], y_max=[2560]))
    det = pd.DataFrame(dict(mes=["2020-08"], tipo=["suelo claro"], area_px=[90], x=[1000], y=[1000]))
    # un pozo a 1 km que empieza a perforarse entre T1 y T2 + 6: el par tendría una locación nueva
    pozos = pd.DataFrame(dict(x=[2000], y=[1000], mes=[pd.Period("2020-10", freq="M")]))
    assert len(candidatos_manuales(det, enc, pozos, invalidos=set())) == 0
