# Elección de la función de pérdida

**Objetivo.** Elegir la pérdida de entrenamiento teniendo en cuenta el desbalance de clases: la locación ocupa alrededor del 0,3 % de los píxeles.

**Configuración.** Modelo principal (siamesa, 6 bandas, fine-tuning) en los cuatro experimentos. Validación cruzada por bloques sobre `train` + `val` con el dataset disponible en ese momento (148 pares, 11 bloques de la Zona Añelo): 5 folds de 28 a 31 pares, con cada bloque entero en un solo fold. Entrenamiento de 50 épocas con AdamW (lr 10⁻³), `ReduceLROnPlateau` (factor 0,5, paciencia 5), batch 8 y giros y rotaciones de 90° como aumento de datos. Los conjuntos de test no se usan. Pérdidas: `src/vmseg/perdidas.py` (con `smp.losses`); notebook: `notebooks/entrenar_kfold.ipynb`.

**Métrica.** IoU de la clase locación en el fold de validación, en la mejor época y como promedio de las últimas 10 épocas (más estable). Se reporta media ± desvío de los 5 folds.

## Resultados

| Pérdida | IoU val (mejor época) | IoU val (promedio últimas 10) | Mejores épocas por fold |
|---|---|---|---|
| CE con pesos `[1, 10]` | 0,720 ± 0,030 | 0,659 ± 0,055 | 34, 26, 43, 8, 27 |
| **CE + Dice** | **0,787 ± 0,038** | **0,760 ± 0,055** | 43, 37, 48, 39, 33 |
| CE + Lovász | 0,788 ± 0,034 | 0,722 ± 0,031 | 38, 29, 43, 30, 50 |
| CE + Dice + Lovász | 0,789 ± 0,033 | 0,760 ± 0,039 | 44, 48, 50, 34, 49 |

IoU de validación (mejor época) por fold. Los folds son los mismos en los cuatro experimentos, así que las filas se comparan directamente:

| Fold | Bloques | Pares val (positivos) | CE con pesos | CE + Dice | CE + Lovász | CE + Dice + Lovász |
|---|---|---|---|---|---|---|
| 0 | 6, 8 | 31 (20) | 0,708 | 0,749 | 0,778 | 0,762 |
| 1 | 0, 4, 5 | 30 (11) | 0,687 | 0,763 | 0,734 | 0,755 |
| 2 | 9, 13 | 30 (18) | 0,750 | 0,815 | 0,797 | 0,809 |
| 3 | 1, 11 | 29 (15) | 0,702 | 0,770 | 0,814 | 0,784 |
| 4 | 2, 7 | 28 (16) | 0,755 | 0,838 | 0,816 | 0,835 |

## Conclusiones

- **Las tres combinaciones con Dice o Lovász superan a la CE con pesos** por unos 0,07 de IoU. CE + Dice gana en los 5 folds (de +0,04 a +0,08), y en el promedio de las últimas 10 épocas la diferencia es mayor (+0,10): además de llegar más alto, el entrenamiento es más estable. Con la CE con pesos el modelo alcanza su mejor época temprano y después empeora (en el fold 3, en la época 8).
- **Entre las tres combinaciones no hay diferencia** en la mejor época (0,787 a 0,789, dentro del desvío; por fold, CE + Dice y CE + Dice + Lovász difieren en menos de 0,015). CE + Lovász es menos estable al final del entrenamiento (0,722 en las últimas 10 épocas).
- **Se elige CE + Dice:** rinde igual que las otras, es la más simple y llega antes a su mejor época (entre la 33 y la 48). CE + Dice + Lovász llega a su mejor época entre la 48 y la 50 en tres folds, lo que sugiere que no termina de converger en 50 épocas.
- La comparación se hizo con 148 pares. Los seis modelos de `modelos.md` se entrenaron después con CE + Dice y el dataset final de 159 pares.

## Archivos

- `<experimento>/resultado.json`: configuración, media y desvío, y el resumen de cada fold.
- `<experimento>/fold<i>/curvas.png`: pérdida por iteración, pérdida por época e IoU de locación por época.
