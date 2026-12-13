# Línea de base sin aprendizaje: reglas multiespectrales

**Objetivo.** Medir cuánto del desempeño de la red viene de lo que aprende y no de que una locación sea, simplemente, un píxel que cambió. Para que la comparación sea justa, la línea de base se arma lo más competitiva posible: usa las seis bandas, sus umbrales se eligen con los mismos pares que la red usa para entrenar y recibe el mismo post-procesamiento que la red (filtro de 50 px) más una limpieza morfológica.

**Configuración.** Código en `src/vmseg/linea_base.py`; experimento en `scripts/linea_base_indices.py`. Se comparan dos líneas de base:

- **Solo brillo** (la de `resultados/errores/errores.md`): un píxel es locación si el brillo visible (promedio de B2, B3 y B4) sube más que un umbral entre T1 y T2; después, objetos ≥ 50 px.
- **Reglas multiespectrales:** un píxel es locación si cumple, a la vez:
  - **se aclaró:** Δbrillo > *b*;
  - **perdió vegetación:** ΔNDVI < −*n*, con NDVI = (B8 − B4) / (B8 + B4);
  - **cambió el suelo:** ΔBSI por debajo o por encima de un umbral (se busca también el signo), con BSI = ((B11 + B4) − (B8 + B2)) / ((B11 + B4) + (B8 + B2));
  - **no es nieve:** NDSI en T2 ≤ *s*, con NDSI = (B3 − B11) / (B3 + B11);
  - **no es agua:** NDWI en T2 ≤ *w*, con NDWI = (B3 − B8) / (B3 + B8);

  y después apertura y cierre morfológicos (cuadrado de 3 × 3) y objetos ≥ 50 px.

**Por qué el BSI baja y la nieve y el agua se filtran en T2.** Antes de fijar las reglas se miró cómo cambia cada índice en los píxeles de locación y de fondo de train + val:

| Índice | Δ en locación: mediana (percentiles 5–95) | Δ en fondo: mediana (percentiles 5–95) | Valor en T2 sobre la locación (percentiles 5–95) |
|---|---|---|---|
| Brillo visible | +0,094 (−0,002 a +0,191) | +0,006 (−0,037 a +0,051) | 0,12 a 0,29 |
| NDVI | −0,077 (−0,152 a −0,015) | −0,003 (−0,084 a +0,074) | 0,03 a 0,11 |
| BSI | −0,057 (−0,120 a +0,009) | −0,006 (−0,053 a +0,039) | 0,05 a 0,15 |
| NDSI | +0,183 (+0,035 a +0,307) | +0,010 (−0,053 a +0,080) | −0,33 a −0,07 |
| NDWI | +0,105 (+0,008 a +0,206) | +0,004 (−0,069 a +0,087) | −0,31 a −0,15 |

El NDVI baja, como se espera al desmontar, pero poco, porque la estepa tiene poca vegetación. El BSI, pensado para resaltar el suelo desnudo, **baja**: el ripio compactado de la locación es más claro en el visible que en el infrarrojo de onda corta, al revés que el suelo natural. Por eso la regla de "sube el BSI" no se impone, sino que se elige el signo con los datos. El NDSI y el NDWI también suben cuando aparece una locación, así que un filtro sobre su cambio borraría las locaciones; la nieve (NDSI > 0,4) y el agua (NDWI > 0) se filtran con el valor en T2, donde las locaciones quedan siempre por debajo de −0,07 y −0,15.

**Elección de los umbrales.** Búsqueda en grilla de 6.048 combinaciones (cada regla con varios umbrales o desactivada, con y sin morfología), maximizando el IoU de locación por píxel:

- **K-fold:** los mismos 5 folds por bloques que los seis modelos (`resultados/kfold/modelos.md`); en cada fold, los umbrales se eligen con los otros cuatro.
- **Test:** los umbrales se eligen con los 159 pares de train + val y se aplican una sola vez a `test_anelo` y `test_externo`. Los intervalos del 95 % de las diferencias salen de un bootstrap pareado sobre los pares (B = 2000).

## Resultados

### K-fold (IoU de locación en validación)

| Fold | Bloques | Siamesa (modelo 1) | Reglas multiespectrales | Solo brillo |
|---|---|---|---|---|
| 0 | 6 | 0,685 | 0,282 | 0,275 |
| 1 | 0, 4, 5 | 0,783 | 0,332 | 0,303 |
| 2 | 1, 9 | 0,790 | 0,528 | 0,364 |
| 3 | 11, 13 | 0,804 | 0,212 | 0,414 |
| 4 | 2, 7, 8 | 0,816 | 0,426 | 0,464 |
| **Media ± desvío** | | **0,775 ± 0,052** | **0,356 ± 0,123** | **0,364 ± 0,078** |

La siamesa le gana a las dos líneas de base en los 5 folds, por 0,26 a 0,59 de IoU. Entre las dos líneas de base no hay diferencia en la media, y las reglas multiespectrales son menos estables: mejoran mucho el fold 2 y empeoran el 3. Los umbrales elegidos varían poco entre folds (Δbrillo > 0,06–0,08; ΔNDVI < −0,02 a −0,05; ΔBSI < 0 a −0,02; `umbrales.csv`), así que la inestabilidad no viene de umbrales distintos, sino de que el mismo umbral fijo funciona en unos bloques y no en otros.

### Test

Umbrales elegidos con train + val: Δbrillo > 0,06, ΔNDVI < −0,03, ΔBSI < −0,02, NDWI en T2 ≤ 0, sin filtro de NDSI, con morfología.

| Test | Modelo | IoU píxel | VP | FP | FN | Precisión (obj.) | Recall (obj.) |
|---|---|---|---|---|---|---|---|
| Añelo | Línea de base: solo brillo | 0,297 | 24 | 21 | 17 | 0,533 | 0,585 |
| Añelo | Línea de base: reglas multiespectrales | 0,482 | 33 | 13 | 8 | 0,717 | 0,805 |
| Añelo | Siamesa | 0,771 | 39 | 11 | 2 | 0,780 | 0,951 |
| Añelo | Siamesa + objetos ≥ 50 px | 0,780 | 39 | 4 | 2 | 0,907 | 0,951 |
| Externo | Línea de base: solo brillo | 0,424 | 46 | 27 | 25 | 0,630 | 0,648 |
| Externo | Línea de base: reglas multiespectrales | 0,410 | 44 | 29 | 27 | 0,603 | 0,620 |
| Externo | Siamesa | 0,802 | 66 | 10 | 5 | 0,868 | 0,930 |
| Externo | Siamesa + objetos ≥ 50 px | 0,803 | 66 | 4 | 5 | 0,943 | 0,930 |

Las dos líneas de base ya incluyen el filtro de 50 px; la comparación justa es con la fila "siamesa + objetos ≥ 50 px".

**Diferencias de IoU por píxel (bootstrap pareado):**

| Test | Comparación | Diferencia | IC 95 % |
|---|---|---|---|
| Añelo | Siamesa + 50 px − reglas multiespectrales | +0,297 | [0,175; 0,434] |
| Externo | Siamesa + 50 px − reglas multiespectrales | +0,393 | [0,308; 0,476] |
| Añelo | Reglas multiespectrales − solo brillo | +0,186 | [0,091; 0,266] |
| Externo | Reglas multiespectrales − solo brillo | −0,015 | [−0,089; 0,047] |

### Ablación: qué aporta cada regla

Para cada variante se elige la mejor combinación en train + val **sin** esa regla y se evalúa en test (`ablacion.csv`):

| Variante | IoU Añelo | IoU externo | Recall (obj.) Añelo | Recall (obj.) externo |
|---|---|---|---|---|
| Todas las reglas | 0,482 | 0,410 | 0,805 | 0,620 |
| Sin brillo | 0,310 | 0,182 | 0,463 | 0,507 |
| Sin NDVI | 0,310 | 0,336 | 0,659 | 0,507 |
| Sin BSI | 0,328 | 0,422 | 0,585 | 0,634 |
| Sin morfología | 0,436 | 0,393 | 0,780 | 0,662 |
| Sin filtro de nieve (NDSI) | 0,482 | 0,410 | 0,805 | 0,620 |
| Sin filtro de agua (NDWI) | 0,483 | 0,410 | 0,805 | 0,620 |

## Conclusiones

- **La red no se explica con reglas físicas.** Aun con seis bandas, umbrales ajustados con los datos de entrenamiento y el mismo post-procesamiento, la mejor línea de base queda 0,30 y 0,39 de IoU por debajo de la siamesa (0,48 y 0,41 contra 0,78 y 0,80) y encuentra 8 de cada 10 locaciones en Añelo y 6 de cada 10 en la zona externa, contra más de 9 de cada 10. Las diferencias son de +0,30 y +0,39 de IoU, con intervalos lejos de 0. El aporte de la red viene de lo que aprende y las reglas por píxel no pueden ver: la forma, el tamaño y el contexto de la locación.
- **Los índices ayudan, pero no generalizan.** Combinar brillo, NDVI y BSI mejora a la línea de base de solo brillo en Añelo (+0,19 de IoU, significativo), pero no en la zona externa ni en el promedio del K-fold, donde además es menos estable entre folds. Un umbral fijo sobre un índice depende del suelo y de la estación de cada lugar; la red, en cambio, rinde igual en la zona externa que en Añelo.
- **Las reglas "de libro" no se trasladan directo a este paisaje.** En la estepa el NDVI casi no cambia y el BSI baja en vez de subir, porque el ripio de la locación es más claro en el visible que el suelo natural. La regla útil es la del signo opuesto al esperado.
- **Los filtros de nieve y de agua no se eligen.** En train + val casi no hay nieve ni agua, así que no mejoran el IoU y la búsqueda los deja apagados o sin efecto. Con un umbral de NDSI elegido mirando el test se sacarían las falsas alarmas de nieve del bloque 12 de Añelo, pero eso sesgaría la comparación a favor de la línea de base.

## Archivos

- `kfold.csv`: IoU de validación de cada fold para las dos líneas de base.
- `test.csv`: métricas en los dos test para las dos líneas de base y la siamesa.
- `bootstrap.csv`: diferencias de IoU con su intervalo del 95 %.
- `ablacion.csv`: la mejor combinación sin cada regla, evaluada en test.
- `umbrales.csv`: umbrales elegidos en cada fold y en train + val.
