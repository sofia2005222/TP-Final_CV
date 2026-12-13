# Predicción con ventanas superpuestas

**Objetivo.** Resolver los errores de borde del recorte (tipo A de `resultados/errores/errores.md`, el error más común: 10 de 28), en los que una locación cortada por el borde del encuadre se ve a medias y el modelo la marca más chica o no la marca.

**Método.** Solo cambia la inferencia; el modelo es el final (siamesa, 6 bandas, fine-tuning), sin reentrenar. Código en `src/vmseg/ventanas.py`; experimento en `scripts/ventanas_superpuestas.py`.

1. Para cada par de test se lee de las imágenes mensuales el encuadre con 128 px de contexto de cada lado (512 × 512), en T1 y T2.
2. Se predice con 9 ventanas de 256 × 256 que se solapan cada 128 px. Así cada píxel del encuadre queda en el centro de alguna ventana.
3. La probabilidad de cada píxel es el promedio de las ventanas que lo cubren, pesado con sen(π(i + ½)/256) en cada eje: 1 en el centro de la ventana y casi 0 en el borde. Manda la ventana en que el píxel está más centrado.
4. Se recorta al encuadre original y se evalúa contra la máscara como siempre.

Control: en los 135 pares, el centro de la ventana grande coincide exactamente con el recorte del par, y "sin ventanas" reproduce las métricas de `resultados/test/test.md`.

**Filtro de tamaño con contexto.** El filtro de 50 px se puede aplicar después de recortar (como hasta ahora) o sobre la predicción de 512 × 512 antes de recortar. La segunda opción mide el área del objeto entero: una locación grande que apenas asoma por el borde no se descarta por chica.

## Resultados

| Test | Ventanas | Filtro de tamaño | IoU píxel | VP | FP | FN | Precisión (obj.) | Recall (obj.) |
|---|---|---|---|---|---|---|---|---|
| Añelo | sin | — | 0,771 | 39 | 11 | 2 | 0,780 | 0,951 |
| Añelo | con | — | 0,779 | 40 | 11 | 1 | 0,784 | 0,976 |
| Añelo | sin | ≥ 50 px | 0,780 | 39 | 4 | 2 | 0,907 | 0,951 |
| Añelo | con | ≥ 50 px | 0,781 | 39 | 5 | 2 | 0,886 | 0,951 |
| Añelo | **con** | **≥ 50 px, con contexto** | **0,783** | **40** | **5** | **1** | **0,889** | **0,976** |
| Externo | sin | — | 0,802 | 66 | 10 | 5 | 0,868 | 0,930 |
| Externo | con | — | 0,811 | 68 | 11 | 3 | 0,861 | 0,958 |
| Externo | sin | ≥ 50 px | 0,803 | 66 | 4 | 5 | 0,943 | 0,930 |
| Externo | **con** | **≥ 50 px, con contexto** | **0,813** | **68** | **4** | **3** | **0,944** | **0,958** |

En la zona externa las dos formas de filtrar dan lo mismo.

### Errores de tipo A

| Par | Error | Sin ventanas | Con ventanas |
|---|---|---|---|
| `anelo_b14_e2_837` | FN: franja de 28 px de una locación cortada por el borde | perdida | **resuelto** |
| `anelo_b15_e3_871` | FP: locación nueva que asoma por el borde y no es la del par | falsa alarma | **resuelto** |
| `externa_b10_e14_891` | FN: locación cortada por el borde inferior izquierdo | perdida | **resuelto** |
| `externa_b10_e14_891` | FP: pedazo de esa locación | falsa alarma | **resuelto** |
| `externa_b11_e7_neg` | FN: locación cortada por el borde inferior | perdida | **resuelto** |
| `externa_b11_e7_neg` | FP: pedazo de esa locación | falsa alarma | **resuelto** |
| `anelo_b03_e8_769` | FN: locación cortada por el borde izquierdo | perdida | sigue |
| `anelo_b03_e8_769` | FP: dos pedazos de esa locación | falsa alarma | sigue |
| `externa_b11_e0_778` | FP: cambio que asoma por el borde izquierdo (4 px) | falsa alarma | sigue |

Se resuelven **6 de los 10 errores de tipo A**: las tres locaciones cortadas que el modelo perdía y sus pedazos. Un error sigue igual si con ventanas hay un error del mismo tipo en el mismo par a menos de 22 px (`errores_tipo_a.csv`).

**Errores nuevos.** Con ventanas aparecen 5 falsas alarmas que antes no estaban, todas de menos de 50 px (7 a 30 px), que el filtro de tamaño saca. Además, una mancha de nieve que ya era falsa alarma (`anelo_b12_e3_neg`, tipo B) pasa de 46 a 54 px y deja de caer en el filtro: por eso en Añelo, con filtro, hay 5 falsas alarmas y no 4.

## Conclusiones

- **Las ventanas superpuestas resuelven la mayoría de los errores de borde sin reentrenar.** Con el filtro de tamaño medido con contexto, el recall por objeto sube de 0,951 a 0,976 en Añelo y de 0,930 a 0,958 en la zona externa: se recuperan 3 de las 7 locaciones perdidas. El IoU sube 0,003 y 0,010.
- **La precisión casi no cambia.** En la zona externa queda igual (0,944) y en Añelo baja de 0,907 a 0,889 por una mancha de nieve que crece apenas por encima de los 50 px: un error de tipo B, no de borde.
- **El filtro de tamaño conviene medirlo con contexto.** Si se mide después de recortar, una locación grande que apenas entra en el encuadre se descarta por chica (`anelo_b14_e2_837`).
- **Los errores de borde que quedan son los más chicos:** una locación de la que entran 2 px y un cambio de 4 px. De las 7 locaciones que se perdían, ahora se pierden 4: las 2 de poco contraste (tipo E), el error de etiqueta (tipo F) y una cortada por el borde.
- **En un uso real**, como el backtesting, el modelo se corre sobre la imagen entera. Ahí las ventanas superpuestas son la forma natural de predecir, y no hay encuadres con bordes artificiales.

## Archivos

- `metricas.csv`: la tabla de resultados.
- `errores_tipo_a.csv`: cada error de tipo A y si sigue con ventanas.
- `errores.csv`: todos los errores por objeto con ventanas (sin filtro de tamaño).
