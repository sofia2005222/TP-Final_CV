# Reentrenamiento con negativos difíciles (#65)

K-fold por bloques (5 folds) del modelo principal (siamesa, 6 bandas, fine-tuning, CE + Dice, 50 épocas) sin y con los 40 negativos difíciles de #64, **en los mismos folds** (`notebooks/entrenar_negativos_dificiles.ipynb`). Cada fold se evaluó igual en las dos versiones (`src/vmseg/negativos_kfold.py`): sobre los pares de val de siempre (los mismos en las dos) y sobre los negativos difíciles de los bloques de val, que ninguna versión vio al entrenar.

| Métrica (5 folds) | Sin | Con |
|---|---|---|
| IoU de locación, val de siempre | 0,759 ± 0,036 | 0,768 ± 0,047 |
| Precisión por objeto, val de siempre | 0,81 ± 0,09 | 0,86 ± 0,09 |
| Recall por objeto, val de siempre | 0,92 ± 0,02 (129 de 141) | 0,90 ± 0,06 (126 de 141) |
| Falsas alarmas, val de siempre | 35 | 25 |
| Falsas alarmas en los 40 negativos difíciles de val | 65 | 7 |
| Píxeles marcados en esos negativos | 4 895 | 363 |
| *Con el filtro de 50 px:* precisión, val de siempre | 0,94 ± 0,07 | 0,94 ± 0,06 |
| *Con el filtro:* falsas alarmas, val de siempre / negativos difíciles | 11 / 26 | 9 / 2 |

Tablas completas en `comparacion.csv` y `por_fold.csv`; curvas en `curvas_<versión>_fold<i>.png`.

**Lectura:**

- **Bajan las falsas alarmas sin perder IoU.** En los pares de val de siempre, 35 → 25 falsas alarmas (−29 %) y la precisión sube de 0,81 a 0,86; el IoU empata (diferencia menor que el desvío entre folds).
- **Casi desaparecen en los negativos difíciles de val** (65 → 7, y 4 895 → 363 píxeles). Son del mismo tipo que los del entrenamiento (nieve, río, caminos, bardas…), así que es esperable; lo que importa es que también bajan en val de siempre.
- **El recall baja un poco:** 3 locaciones menos de 141 (0,92 → 0,90), sobre todo en el fold 2. Está dentro del ruido entre folds, pero hay que mirarlo en test (#66).
- **Con el filtro de 50 px la diferencia se achica:** el filtro ya saca casi todas las falsas alarmas chicas (precisión 0,94 en las dos). Los negativos difíciles sacan las grandes, que el filtro no saca (26 → 2 en los negativos difíciles de val).

**Para el informe:**

- La versión "sin" se volvió a correr (0,759) en vez de usar la del #20 (0,776): el entrenamiento en GPU no es del todo reproducible, y la comparación justa es con las dos corridas en las mismas condiciones.
- Sesgo leve a favor de "con": su mejor época se eligió con la validación que incluye los negativos difíciles de esos bloques.

**Modelo final:** `siamesa_hn`, con los 199 pares (159 + 40) durante 36 épocas (la mediana de las mejores épocas de "con": 46, 37, 31, 34, 36). `final.json` en esta carpeta; `final.pt` va en `gs://vmseg-imagenes/modelos/final/siamesa_hn/`. Se evalúa en test y backtesting en #66.
