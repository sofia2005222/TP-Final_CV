# Evaluación en los conjuntos de test

**Objetivo.** Medir el desempeño de los modelos finales en datos nunca vistos y poner a prueba H3 (generalización a otra zona) y H4 (siamesa contra fusión temprana).

**Configuración.** Los dos modelos finales (siamesa y fusión temprana), entrenados con los 159 pares de `train` + `val`, se evalúan en `test_anelo` (52 pares, bloques de la Zona Añelo no usados para entrenar) y `test_externo` (83 pares, otra zona y otras operadoras). Métricas de `src/vmseg/metricas.py`; por objeto, una predicción coincide con una locación real si su IoU es ≥ 0,3. Intervalos del 95 % por bootstrap sobre pares (B = 2000). Notebook: `notebooks/evaluar_test.ipynb`.

## Resultados (clase locación)

| Modelo | Test | Pares | Con locación | IoU píxel | F1 píxel | VP | FP | FN | Precisión (obj.) | Recall (obj.) |
|---|---|---|---|---|---|---|---|---|---|---|
| Siamesa | Añelo | 52 | 30 | 0,771 | 0,871 | 39 | 11 | 2 | 0,780 | 0,951 |
| Siamesa | Externo | 83 | 45 | 0,802 | 0,890 | 66 | 10 | 5 | 0,868 | 0,930 |
| Fusión temprana | Añelo | 52 | 30 | 0,737 | 0,849 | 37 | 13 | 4 | 0,740 | 0,902 |
| Fusión temprana | Externo | 83 | 45 | 0,725 | 0,840 | 62 | 11 | 9 | 0,849 | 0,873 |
| Línea de base: reglas multiespectrales | Añelo | 52 | 30 | 0,482 | — | 33 | 13 | 8 | 0,717 | 0,805 |
| Línea de base: reglas multiespectrales | Externo | 83 | 45 | 0,410 | — | 44 | 29 | 27 | 0,603 | 0,620 |

La línea de base sin aprendizaje (`resultados/linea_base/linea_base.md`) usa reglas sobre el cambio de brillo, NDVI y BSI con umbrales elegidos en train + val, e incluye el filtro de 50 px; con ese mismo filtro, la siamesa da 0,780 y 0,803. La siamesa la supera por +0,30 (IC 95 % [0,18; 0,43]) en Añelo y +0,39 ([0,31; 0,48]) en la zona externa.

"Con locación" cuenta los pares cuya máscara tiene algún píxel de locación. En `test_anelo` son 30 y no 28 (los positivos del dataset) porque en 2 pares negativos la validación encontró una locación nueva que no figura en el padrón.

**Intervalos del 95 % del IoU por píxel:**

| Modelo | Test | IoU píxel | IC 95 % |
|---|---|---|---|
| Siamesa | Añelo | 0,771 | [0,683; 0,845] |
| Siamesa | Externo | 0,802 | [0,744; 0,849] |
| Fusión temprana | Añelo | 0,737 | [0,626; 0,837] |
| Fusión temprana | Externo | 0,725 | [0,656; 0,791] |

**H3, Añelo menos zona externa:**

| Modelo | Diferencia de IoU | IC 95 % |
|---|---|---|
| Siamesa | −0,031 | [−0,137; 0,064] |
| Fusión temprana | 0,013 | [−0,120; 0,130] |

**H4, siamesa menos fusión temprana (bootstrap pareado):**

| Test | Diferencia de IoU | IC 95 % |
|---|---|---|
| Añelo | 0,034 | [−0,060; 0,127] |
| Externo | 0,077 | [0,038; 0,123] |

**Acuerdo entre etiquetadoras.** Diez pares (7 con locación y 3 negativos) fueron validados por una segunda persona a partir de la misma propuesta de SAM:

| Par | IoU píxel | VP | FP | FN |
|---|---|---|---|---|
| `anelo_b06_e6_913` | 0,356 | 2 | 0 | 1 |
| `anelo_b10_e5_785` | 1,000 | 1 | 0 | 0 |
| `externa_b11_e0_748` | 1,000 | 1 | 0 | 0 |
| `anelo_b02_e14_878` | 1,000 | 1 | 0 | 0 |
| `externa_b08_e12_987` | 1,000 | 1 | 0 | 0 |
| `anelo_b09_e11_939` | 1,000 | 1 | 0 | 0 |
| `externa_b01_e5_708` | 1,000 | 2 | 0 | 0 |
| 3 negativos (`anelo_b11_e6_neg`, `anelo_b13_e2_neg`, `anelo_b05_e8_neg`) | — | 0 | 0 | 0 |

Acuerdo total: IoU por píxel de locación 0,752; precisión y recall por objeto 1,00 y 0,90.

## Figuras

- `matrices_confusion.png`: matrices de confusión por píxel.
- `ejemplos_test_anelo.png`, `ejemplos_test_externo.png`: mejores pares, peores pares con locación y falsas alarmas.

## Conclusiones

- **El modelo final (siamesa) encuentra casi todas las locaciones nuevas.** El recall por objeto es 0,95 en `test_anelo` (39 de 41) y 0,93 en `test_externo` (66 de 71). Por píxel, no detecta el 10 % (Añelo) y el 15 % (externo) del área de locación. En los peores pares con locación de Añelo (`anelo_b03_e11_634`, IoU 0,48; `anelo_b15_e3_936`, 0,64) el modelo encuentra las locaciones pero las dibuja más chicas que la máscara: el error es de borde, no de detección.
- **El error principal son las falsas alarmas.** La precisión por objeto es 0,78 en Añelo (11 objetos falsos) y 0,87 en la zona externa (10). Son manchas chicas: en Añelo suman 2.167 píxeles, contra 11.436 de locación bien detectada. En los ejemplos aparecen tres tipos: manchas claras que están en T2 y no en T1, probablemente nieve o nubes que la mediana mensual no filtró (`anelo_b12_e13_neg`, `anelo_b12_e6_neg`); una pileta existente que en T2 se llenó de agua (`externa_b11_e15_neg`); y un tramo de camino nuevo (`externa_b08_e13_neg`). El análisis detallado está en `resultados/errores/errores.md`.
- **H3 (generalización): no se cumple.** Se esperaba que el desempeño cayera en la zona externa, con otras operadoras y otro paisaje, y no cae. Con la siamesa el IoU es 0,77 en Añelo y 0,80 en la zona externa; la diferencia (−0,03) tiene un intervalo de [−0,14; +0,06], que contiene el 0. Con la fusión temprana pasa lo mismo. El modelo no aprendió la forma de construir de la operadora dominante en Añelo: reconoce igual de bien las locaciones de Tecpetrol, Total y Pluspetrol.
- **H4 (arquitectura): se cumple en la zona externa.** En Añelo la siamesa supera a la fusión temprana por +0,03, con intervalo [−0,06; +0,13]: dentro del ruido, como en el K-fold. En la zona externa la diferencia es +0,08, con intervalo [+0,04; +0,12], que no contiene el 0. La matriz de confusión lo muestra: la fusión temprana pierde el 24 % de los píxeles de locación de la zona externa y la siamesa, el 15 %. Comparar las dos fechas con el mismo encoder generaliza mejor a un paisaje nuevo que apilarlas en la entrada, algo que el K-fold no podía mostrar porque todos sus pares son de Añelo.
- **El modelo está al nivel del acuerdo entre etiquetadoras.** El IoU entre las dos validaciones es 0,752, y el modelo da 0,77 y 0,80 en test: está cerca del techo que permiten las máscaras. Es una referencia frágil: 6 de los 7 pares con locación dan 1,000 porque las dos validaciones aceptaron la misma propuesta de SAM, y el total lo baja casi solo `anelo_b06_e6_913` (0,356), el único par corregido a mano de forma distinta.
- **Error de etiqueta en test.** En `externa_b08_e12_648` la máscara marca la locación como nueva, pero el desmonte ya se ve en T1 (junio de 2020) con el mismo tamaño: por la regla del proyecto es fondo. El modelo no marca nada, que es lo correcto, pero cuenta como falso negativo; sin ese par, el recall en `test_externo` sería 66 de 70 (0,94). Las métricas no se corrigieron, porque arreglar solo las máscaras donde el modelo falla sesgaría el test a su favor.
- **Limitaciones.** Con 52 y 83 pares los intervalos son anchos (±0,05 a ±0,10 de IoU), así que solo se pueden afirmar diferencias grandes. Los modelos son de 2 clases: la pileta se evalúa como parte de la locación.
