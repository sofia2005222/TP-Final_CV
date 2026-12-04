"""
Figuras del informe que salen del dataset (#23): mapa de zonas y splits, y ejemplos de pares.

    python scripts/figuras_informe.py [carpeta_pares]

`carpeta_pares` es una carpeta con pares validados (por defecto pares_sofi/, la de la validación):
las máscaras de data/pares/ son las propuestas de SAM, no las validadas. Las figuras quedan en
informe/figuras/.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from vmseg.encuadres import bloques, split_de_bloque

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "informe" / "figuras"
COLORES_SPLIT = {"train": "#4C78A8", "val": "#F2B701", "test_anelo": "#E45756", "test_externo": "#9D755D"}
POSITIVO, NEGATIVO = "anelo_b11_e8_843", "anelo_b06_e14_neg"


def mapa_zonas():
    locaciones = pd.read_csv(RAIZ / "data" / "locaciones_vaca_muerta.csv", keep_default_na=False)
    fecha = pd.to_datetime(locaciones["fecha_primer_pozo"], errors="coerce")
    en_zonas = (locaciones["en_zona_anelo"].astype(str) == "True") | (locaciones["en_zona_test_externo"].astype(str) == "True")
    locaciones = locaciones[en_zonas]
    nuevas = locaciones[fecha[en_zonas].between("2019-07-01", "2023-12-31") & (locaciones["correccion"] == "")]

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    for zona in ("anelo", "externa"):
        for b, (x0, y0, x1, y1) in bloques(zona).items():
            split = split_de_bloque(zona, b)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=COLORES_SPLIT[split], alpha=0.35,
                                   edgecolor="white", linewidth=0.8))
    ax.scatter(locaciones["lon"], locaciones["lat"], s=1, c="0.55", linewidths=0)
    ax.scatter(nuevas["lon"], nuevas["lat"], s=4, c="black", linewidths=0)
    ax.text(-68.675, -38.105, "Zona Añelo", ha="center", va="bottom", fontsize=8)
    ax.text(-69.10, -38.285, "Zona externa", ha="center", va="bottom", fontsize=8)

    ax.set_xlim(-69.28, -68.47)
    ax.set_ylim(-38.63, -38.04)
    ax.set_aspect(1 / np.cos(np.radians(38.35)))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Longitud", fontsize=7)
    ax.set_ylabel("Latitud", fontsize=7)
    leyenda = [Patch(facecolor=c, alpha=0.5, label=s) for s, c in COLORES_SPLIT.items()]
    leyenda += [plt.Line2D([], [], marker="o", ls="", ms=2, color="black", label="locación nueva"),
                plt.Line2D([], [], marker="o", ls="", ms=1.5, color="0.55", label="otras locaciones")]
    ax.legend(handles=leyenda, fontsize=6, loc="upper left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(SALIDA / "zonas.png", dpi=300)
    plt.close(fig)


def leer_rgb(ruta):
    """Color natural (B4, B3, B2) como (H, W, 3)."""
    with rasterio.open(ruta) as f:
        return f.read([3, 2, 1]).transpose(1, 2, 0)


def estirar(*imgs):
    """Estira las imágenes con los mismos percentiles 2 y 98, así T1 y T2 se comparan."""
    lo, hi = np.nanpercentile(np.stack(imgs), [2, 98])
    return [np.clip((img - lo) / (hi - lo), 0, 1) for img in imgs]


def ejemplos_pares(carpeta):
    indice = pd.read_csv(carpeta / "indice.csv").set_index("id")
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.8))
    cmap_mascara = ListedColormap(["black", "red", "cyan"])
    for fila, id_par in zip(axes, (POSITIVO, NEGATIVO)):
        par = indice.loc[id_par]
        with rasterio.open(carpeta / f"{id_par}_dndvi.tif") as f:
            dndvi = f.read(1)
        with rasterio.open(carpeta / f"{id_par}_mask.tif") as f:
            mascara = f.read(1)
        t1, t2 = estirar(leer_rgb(carpeta / f"{id_par}_t1.tif"), leer_rgb(carpeta / f"{id_par}_t2.tif"))
        paneles = [
            (t1, {}, f"T1 ({par['mes_t1']})"),
            (t2, {}, f"T2 ({par['mes_t2']})"),
            (dndvi, dict(cmap="gray", vmin=0, vmax=np.nanpercentile(dndvi, 99.5)), "Caída del NDVI"),
            (mascara, dict(cmap=cmap_mascara, vmin=0, vmax=2, interpolation="nearest"), "Máscara"),
        ]
        for ax, (img, kw, titulo) in zip(fila, paneles):
            ax.imshow(img, **kw)
            ax.set_title(titulo, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fila[0].set_ylabel("Positivo" if id_par == POSITIVO else "Negativo", fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "ejemplos_dataset.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "pares_sofi"
    mapa_zonas()
    ejemplos_pares(carpeta)
    print("Figuras en", SALIDA)
