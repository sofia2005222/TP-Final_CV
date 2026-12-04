# Evaluación en test (#21)

Modelos finales del #20 (entrenados con los 159 pares de train + val), evaluados en `test_anelo` y `test_externo`.
Notebook: `notebooks/evaluar_test.ipynb`. Métricas de `src/vmseg/metricas.py`; por objeto, coincidencia con IoU ≥ 0,3.
Intervalos del 95 % con bootstrap sobre pares (B = 2000).

`con_locacion` cuenta los pares cuya máscara tiene algún píxel de locación. En `test_anelo` son 30 y no 28 (los positivos del dataset) porque en 2 pares negativos quien validó marcó una locación nueva que no está en el padrón.

## Resultados (clase locación)

| modelo              | split        |   pares |   con_locacion |   iou_pixel |   f1_pixel |   vp |   fp |   fn |   precision_obj |   recall_obj |
|:--------------------|:-------------|--------:|---------------:|------------:|-----------:|-----:|-----:|-----:|----------------:|-------------:|
| 1 · siamesa         | test_anelo   |      52 |             30 |       0.771 |      0.871 |   39 |   11 |    2 |           0.78  |        0.951 |
| 1 · siamesa         | test_externo |      83 |             45 |       0.802 |      0.89  |   66 |   10 |    5 |           0.868 |        0.93  |
| 2 · fusión temprana | test_anelo   |      52 |             30 |       0.737 |      0.849 |   37 |   13 |    4 |           0.74  |        0.902 |
| 2 · fusión temprana | test_externo |      83 |             45 |       0.725 |      0.84  |   62 |   11 |    9 |           0.849 |        0.873 |

## Intervalos de confianza del IoU por píxel

| modelo              | split        |   iou_pixel |   ic_inf |   ic_sup |
|:--------------------|:-------------|------------:|---------:|---------:|
| 1 · siamesa         | test_anelo   |       0.771 |    0.683 |    0.845 |
| 1 · siamesa         | test_externo |       0.802 |    0.744 |    0.849 |
| 2 · fusión temprana | test_anelo   |       0.737 |    0.626 |    0.837 |
| 2 · fusión temprana | test_externo |       0.725 |    0.656 |    0.791 |

## H3: Añelo contra zona externa

| modelo              |   dif_anelo_menos_externo |   ic_inf |   ic_sup |
|:--------------------|--------------------------:|---------:|---------:|
| 1 · siamesa         |                    -0.031 |   -0.137 |    0.064 |
| 2 · fusión temprana |                     0.013 |   -0.12  |    0.13  |

## H4: siamesa contra fusión temprana (bootstrap pareado)

| split        |   dif_siamesa_menos_fusion |   ic_inf |   ic_sup |
|:-------------|---------------------------:|---------:|---------:|
| test_anelo   |                      0.034 |   -0.06  |    0.127 |
| test_externo |                      0.077 |    0.038 |    0.123 |

## Acuerdo entre etiquetadoras

| id                  | segunda   |   iou_pixel |   vp |   fp |   fn |
|:--------------------|:----------|------------:|-----:|-----:|-----:|
| anelo_b06_e6_913    | agus      |       0.356 |    2 |    0 |    1 |
| anelo_b10_e5_785    | agus      |       1     |    1 |    0 |    0 |
| anelo_b11_e6_neg    | agus      |     nan     |    0 |    0 |    0 |
| externa_b11_e0_748  | agus      |       1     |    1 |    0 |    0 |
| anelo_b02_e14_878   | bian      |       1     |    1 |    0 |    0 |
| anelo_b13_e2_neg    | bian      |     nan     |    0 |    0 |    0 |
| externa_b08_e12_987 | bian      |       1     |    1 |    0 |    0 |
| anelo_b05_e8_neg    | sofi      |     nan     |    0 |    0 |    0 |
| anelo_b09_e11_939   | sofi      |       1     |    1 |    0 |    0 |
| externa_b01_e5_708  | sofi      |       1     |    2 |    0 |    0 |

Acuerdo total (10 pares): IoU por píxel de locación = 0.752; precisión / recall por objeto = 1.00 / 0.90.

## Figuras

- `matrices_confusion.png`
- `ejemplos_test_anelo.png`, `ejemplos_test_externo.png`: mejores, peores con locación y falsas alarmas


## Conclusiones

- **El modelo final (siamesa) encuentra casi todas las locaciones nuevas.** El recall por objeto es 0,95 en `test_anelo` (39 de 41) y 0,93 en `test_externo` (66 de 71). Por píxel, se le escapa el 10 % (Añelo) y el 15 % (externo) del área de locación. En los peores pares con locación de Añelo (`anelo_b03_e11_634`, IoU 0,48; `anelo_b15_e3_936`, 0,64) el modelo sí encuentra las locaciones, pero las dibuja más chicas que la máscara: el error es de borde, no de detección.
- **Su error principal son las falsas alarmas.** La precisión por objeto es 0,78 en Añelo (11 objetos falsos) y 0,87 en la zona externa (10). Son manchas chicas: en Añelo suman 2.167 píxeles, contra 11.436 de locación bien detectada. En los ejemplos aparecen tres tipos: manchas blancas que están en T2 y no en T1, probablemente nieve o nubes que la mediana mensual no filtró (`anelo_b12_e13_neg`, `anelo_b12_e6_neg`); una pileta que ya existía y en T2 se llenó de agua (`externa_b11_e15_neg`), que cambia de color pero no es nueva; y un tramo de camino nuevo (`externa_b08_e13_neg`, 35 píxeles), que es fondo. Para el uso comercial es el error menos grave (se revisa la alerta y se descarta), pero es lo primero a mejorar. El análisis completo está en `resultados/errores/errores.md` (#25).
- **H3 (generalización): no se cumple.** Esperábamos que el desempeño cayera en la zona externa, con otras operadoras y otro paisaje, y no cae. Con la siamesa, el IoU es 0,77 en Añelo y 0,80 en la zona externa; la diferencia (−0,03) tiene un intervalo del 95 % de [−0,14; +0,06], que contiene el 0. Con la fusión temprana pasa lo mismo (+0,01, [−0,12; +0,13]). El modelo no aprendió "la forma de construir de YPF": reconoce locaciones de Tecpetrol, Total y Pluspetrol igual de bien.
- **H4 (arquitectura): se cumple en la zona externa.** En Añelo la siamesa supera a la fusión temprana por +0,03, con intervalo [−0,06; +0,13]: dentro del ruido, como en el K-fold. En la zona externa la diferencia es +0,08, con intervalo [+0,04; +0,12], que no contiene el 0: es significativa. La matriz de confusión lo muestra: la fusión temprana pierde el 24 % de los píxeles de locación de la zona externa y la siamesa, el 15 %. Comparar las fechas con el mismo encoder generaliza mejor a un paisaje nuevo que apilarlas en la entrada. El K-fold no podía mostrarlo porque todos sus pares eran de Añelo.
- **Acuerdo entre etiquetadoras: el modelo está al nivel del acuerdo entre nosotras, pero el dato es frágil.** Sobre los 10 pares validados dos veces, el IoU por píxel entre las dos validaciones es 0,752, con precisión 1,00 y recall 0,90 por objeto. El modelo (0,77 y 0,80 en test) queda en ese mismo nivel, es decir, cerca del techo que permiten las máscaras. Dos advertencias: 6 de los 7 pares con locación dan 1,000, lo que indica que las dos aceptaron la misma propuesta de SAM sin cambios, y el total lo baja casi solo `anelo_b06_e6_913` (0,356), el único par que se corrigió a mano distinto. Con tan pocos pares, el techo es una referencia y no una medida precisa.
- **Un error en la máscara:** En `externa_b08_e12_648` (locación 648, Tecpetrol, primer pozo el 21/12/2020) la máscara marca la locación como nueva, pero el desmonte ya se ve en T1 (junio de 2020) con el mismo tamaño: por la regla del proyecto es fondo, y al validar correspondía marcar el par con `t1_menos_12`. El modelo no marca nada, que es lo correcto, pero cuenta como falso negativo. Sin ese par, el recall en `test_externo` sería 66 de 70 (0,94). No corregimos las métricas: arreglar solo las máscaras donde el modelo falla sesgaría el test a su favor. Para corregirlo bien habría que revisar con el mismo criterio todos los pares donde modelo y máscara no coinciden; queda documentado como error de etiqueta (tipo F) en `resultados/errores/errores.md`.
- **Limitaciones.** Con 52 y 83 pares los intervalos son anchos (±0,05 a ±0,10 de IoU), así que solo se pueden afirmar diferencias grandes. Los modelos son de 2 clases: la pileta se evalúa como parte de la locación.
