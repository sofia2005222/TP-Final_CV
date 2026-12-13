import numpy as np
import pandas as pd
import torch

from vmseg.config import DatasetConfig
from vmseg.dataset_pares import INDICE_NEGATIVOS_DIFICILES
from vmseg.negativos_kfold import comparar, evaluar_fold, ids_validacion, metricas
from vmseg.par import generar_pares_falsos


class Constante(torch.nn.Module):
    """Modelo falso: marca locación en un cuadrado fijo de 10 × 10 px."""
    def forward(self, x):
        out = torch.zeros(x.shape[0], 2, x.shape[2], x.shape[3])
        out[:, 0] = 1
        out[:, 1, 2:12, 2:12] = 2
        return out


def _carpeta(tmp_path):
    generar_pares_falsos(tmp_path, n=12, tamano=32)
    ind = pd.read_csv(tmp_path / "indice.csv")
    hn = ind[ind["split"].isin(["train", "val"])].head(3).assign(id=lambda d: "hn_" + d["id"])
    for r in hn.itertuples():
        for s in ("_t1.tif", "_t2.tif", "_mask.tif"):
            (tmp_path / f"{r.id}{s}").write_bytes((tmp_path / f"{r.id[3:]}{s}").read_bytes())
    hn.to_csv(tmp_path / INDICE_NEGATIVOS_DIFICILES, index=False)
    return hn


def test_ids_validacion(tmp_path):
    hn = _carpeta(tmp_path)
    vistos_base, vistos_hn = [], []
    for fold in range(2):
        base, dif = ids_validacion(tmp_path, fold, k=2)
        assert not any(i.startswith("hn_") for i in base) and all(i.startswith("hn_") for i in dif)
        vistos_base += base
        vistos_hn += dif
    assert sorted(vistos_hn) == sorted(hn["id"])
    assert len(set(vistos_base)) == len(vistos_base)


def test_metricas_y_filtro():
    real = np.zeros((32, 32), np.uint8)
    pred = np.zeros((32, 32), np.uint8)
    pred[0:3, 0:3] = 1            # 9 px: falsa alarma chica
    m = metricas([(real, pred)])
    assert m["fp"] == 1 and m["pixeles_marcados"] == 9
    assert metricas([(real, pred)], minimo=10)["fp"] == 0
    assert np.isnan(metricas([])["iou"])


def test_evaluar_fold_y_comparar(tmp_path):
    _carpeta(tmp_path)
    config = DatasetConfig(data_root=str(tmp_path), num_classes=2, batch_size=2, num_workers=0)
    mean, std = torch.zeros(6), torch.ones(6)
    r = [evaluar_fold(Constante(), config, f, mean, std, k=2, minimo=50) for f in range(2)]
    assert sum(x["pares_val_hn"] for x in r) == 3
    # el filtro nunca suma falsas alarmas; el cuadrado del modelo falso (100 px) lo pasa
    assert all(x["val_fp_f50"] <= x["val_fp"] and x["hn_pixeles_marcados"] == 100 * x["pares_val_hn"] for x in r)
    assert all(x["hn_pixeles_marcados_f200"] == 0 for x in
               [evaluar_fold(Constante(), config, f, mean, std, k=2, minimo=200) for f in range(2)])
    t = comparar(r, r)
    assert len(t) == 12 and (t["sin"] == t["con"]).all()
