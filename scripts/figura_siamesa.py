"""
Esquema de la red siamesa (FC-Siam-diff) para el informe, con un par real del dataset.

    python scripts/figura_siamesa.py

Deja informe/figuras/siamesa.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Circle, FancyBboxPatch
from scipy import ndimage

RAIZ = Path(__file__).resolve().parents[1]
PARES = RAIZ / "data" / "pares"
SALIDA = RAIZ / "informe" / "figuras" / "siamesa.png"
PAR = "anelo_b11_e8_843"

NARANJA = "#E07B39"
GRIS = "#5F6B73"
ENC = "#E8ECEF"
DEC = "#C9D3DA"


def rgb(cual):
    with rasterio.open(PARES / f"{PAR}_{cual}.tif") as f:
        return f.read([3, 2, 1]).transpose(1, 2, 0)


def flecha(ax, x0, y0, x1, y1, color=GRIS, ls="-", lw=1.2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=9, shrinkA=0, shrinkB=0))


def bloque(ax, xc, yc, ancho, alto, color):
    ax.add_patch(FancyBboxPatch((xc - ancho / 2, yc - alto / 2), ancho, alto, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=color, ec=GRIS, lw=0.9, zorder=2))


def imagen(ax, img, x0, y0, lado, titulo=None, borde=None):
    ax.imshow(img, extent=(x0, x0 + lado, y0, y0 + lado), zorder=1, interpolation="bilinear")
    if borde:
        ax.add_patch(plt.Rectangle((x0, y0), lado, lado, fill=False, ec=borde, lw=1.5, zorder=3))
    if titulo:
        ax.text(x0 + 0.06, y0 + lado - 0.06, titulo, ha="left", va="top", fontsize=8, fontweight="bold",
                color="white", bbox=dict(fc="black", ec="none", pad=1.5), zorder=4)


def main():
    t1, t2 = rgb("t1"), rgb("t2")
    lo, hi = np.nanpercentile(np.stack([t1, t2]), [2, 98])
    t1, t2 = (np.clip((np.nan_to_num(i) - lo) / (hi - lo), 0, 1) for i in (t1, t2))
    with rasterio.open(PARES / f"{PAR}_mask.tif") as f:
        mask = np.isin(f.read(1), (1, 2))
    borde = mask & ~ndimage.binary_erosion(mask, iterations=2)
    salida = t2 * 0.55 + 0.45
    salida[mask] = salida[mask] * 0.35 + np.array([0.88, 0.48, 0.22]) * 0.65
    salida[borde] = [0.88, 0.48, 0.22]

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(-2.75, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")

    lado = 1.55
    xs = [2.5, 3.5, 4.5, 5.5]
    altos = [1.5, 1.15, 0.85, 0.55]
    separacion = 1.05                                  # del centro al borde interno de los bloques del encoder
    yc_arriba = [separacion + a / 2 for a in altos]
    yc_abajo = [-y for y in yc_arriba]
    imagen(ax, t1, 0.05, separacion, lado, "T1")
    imagen(ax, t2, 0.05, -separacion - lado, lado, "T2")
    for i, (x, a) in enumerate(zip(xs, altos)):
        bloque(ax, x, yc_arriba[i], 0.42, a, ENC)
        bloque(ax, x, yc_abajo[i], 0.42, a, ENC)
        flecha(ax, x, separacion, x, 0.2)
        flecha(ax, x, -separacion, x, -0.2)
        ax.add_patch(Circle((x, 0), 0.2, fc=NARANJA, ec="none", zorder=3))
        ax.text(x, -0.015, "−", ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=4)
    for i in range(3):
        flecha(ax, xs[i] + 0.21, yc_arriba[i], xs[i + 1] - 0.21, yc_arriba[i + 1], lw=0.9)
        flecha(ax, xs[i] + 0.21, yc_abajo[i], xs[i + 1] - 0.21, yc_abajo[i + 1], lw=0.9)
    flecha(ax, 0.05 + lado + 0.1, separacion + lado / 2, xs[0] - 0.25, yc_arriba[0])
    flecha(ax, 0.05 + lado + 0.1, -separacion - lado / 2, xs[0] - 0.25, yc_abajo[0])
    ax.text(4.0, 3.2, "Encoder ResNet-34", fontsize=8.5, fontweight="bold", ha="center", va="center")
    ax.text(4.0, 2.9, "mismos pesos para T1 y T2", fontsize=7.5, color=GRIS, ha="center", va="center")
    ax.text(2.15, 0, r"$|f_2 - f_1|$", fontsize=9, color=NARANJA, ha="right", va="center")

    # decoder: cada bloque recibe la diferencia del nivel de su resolución (conexiones de salto)
    xd = [7.2, 8.2, 9.2, 10.2]
    altos_d = altos[::-1]
    flecha(ax, xs[3] + 0.2, 0, xd[0] - 0.22, 0, color=NARANJA, lw=1.3)
    for i, (x, a) in enumerate(zip(xd, altos_d)):
        bloque(ax, x, 0, 0.42, a, DEC)
        if i < 3:
            flecha(ax, x + 0.21, 0, xd[i + 1] - 0.21, 0)
    for k, nivel in enumerate([2, 1, 0]):              # niveles 3, 2 y 1 → bloques 2, 3 y 4 del decoder
        x0, x1 = xs[nivel], xd[k + 1]
        y = -0.5 - 0.2 * k
        ax.plot([x0 + 0.14, x0 + 0.14, x1], [-0.14, y, y], color=NARANJA, lw=1.0, ls=(0, (3, 2)), zorder=1.5)
        flecha(ax, x1, y, x1, -altos_d[k + 1] / 2, color=NARANJA, lw=1.0)
    ax.text(8.7, 1.05, "Decoder U-Net", fontsize=8.5, fontweight="bold", ha="center")

    flecha(ax, xd[3] + 0.22, 0, 11.35, 0)
    lado_s = 3.4
    imagen(ax, salida, 11.5, -lado_s / 2, lado_s, borde=NARANJA)
    ax.text(11.5 + lado_s / 2, lado_s / 2 + 0.15, "Máscara de locación nueva", fontsize=8.5, fontweight="bold",
            color=NARANJA, ha="center", va="bottom")

    fig.savefig(SALIDA, dpi=300, bbox_inches="tight", facecolor="white")
    print(SALIDA)


if __name__ == "__main__":
    main()
