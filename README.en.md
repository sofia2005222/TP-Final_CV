# Early detection of oil well pads in Vaca Muerta 🛰️

[Español](README.md) · **English**

**Computer vision on Sentinel-2 satellite imagery:** a siamese network detects new oil well pads in
Vaca Muerta (Argentina) **about 2 months before drilling starts**, before they show up in official records.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-4285F4?logo=googleearth&logoColor=white)
![Segmentation](https://img.shields.io/badge/U--Net-Change%20segmentation-2E7D32)
![SAM](https://img.shields.io/badge/SAM-Labeling-6E56CF)

> I308 Computer Vision · Universidad de San Andrés · 2026
> Full report (in Spanish): [PDF](informe/Informe_TPF_Barrena_Bottino_Paz.pdf) · [LaTeX](informe/informe.tex)

![Examples from the external test](informe/figuras/ejemplos_portada.png)
<sub>Two of the best cases from the external test (an area the model never saw): the image before (T1), after (T2), the hand-labeled new well pad, and the model's prediction.</sub>

## Summary

- **Problem**: before drilling a well, operators clear a rectangle of land (the *well pad*) that is
  visible from space months in advance. Detecting it early is market intelligence for service
  companies, operators and investors.
- **Approach**: bi-temporal change segmentation with a **siamese U-Net** (shared ResNet-34 encoder) on
  6 Sentinel-2 bands. Custom dataset of 294 image pairs, with masks proposed by **SAM** and validated by
  hand in QGIS.
- **Real generalization**: the test set includes an area run by other operators that was never used for training.

### Results

| Test | Pixel IoU | Object recall | Object precision |
|---|---|---|---|
| Añelo (unseen blocks) | 0.77 | 0.95 | 0.78 |
| External area (other operators) | 0.80 | 0.93 | 0.87 |

| Backtesting 2019–2023 | Detected on time | Median lead time |
|---|---|---|
| Añelo (29 well pads) | 100% | 2 months |
| External area (47 well pads) | 94% | 2 months |

- The model matches inter-annotator agreement (IoU 0.75) and clearly beats a rule-based multispectral
  baseline with no learning (IoU 0.78–0.80 vs. 0.41–0.48).
- Retraining with *hard negatives* cuts unregistered detections in the backtest from 395 to 141 while
  still detecting the same well pads on time.

![Siamese network](informe/figuras/siamesa.png)

**Stack:** Python · PyTorch · segmentation_models_pytorch · Google Earth Engine · Segment Anything (SAM) ·
QGIS · Google Colab · Google Cloud Storage

**Team:** Sofía Bottino · Agustina Barrena · Bianca Paz

---

The full documentation (data, architectures, training, metrics, design decisions and how to run it) is
in Spanish: see [Documentación completa](README.md#documentación-completa).
