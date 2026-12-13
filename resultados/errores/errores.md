# Análisis de errores y casos patológicos

**Objetivo.** Entender en qué se equivoca el modelo final, agrupar los errores en tipos con una hipótesis para cada uno y probar post-procesamientos que reduzcan las falsas alarmas.

**Configuración.** Modelo final (siamesa, 6 bandas, fine-tuning) sobre `test_anelo` (52 pares) y `test_externo` (83). Notebook: `notebooks/analisis_errores.ipynb`.

**Método.** Se predicen los dos test y se toma cada error **por objeto**, con la misma regla que `metricas.py`: un objeto predicho y uno real coinciden si su IoU es ≥ 0,3. Los reales sin pareja son locaciones perdidas (FN) y los predichos sin pareja, falsas alarmas (FP). Son 28 errores: 21 FP y 7 FN (Añelo: 11 y 2; externo: 10 y 5). Cada uno se inspeccionó visualmente (T1, T2, máscara, predicción y probabilidad) y se clasificó en `clasificacion.csv`.

## Resultados

### Tipos de error

| Tipo | Falsas alarmas | Perdidas | Total |
|---|---|---|---|
| A. Borde del recorte | 6 | 4 | 10 |
| B. Nieve o nubes | 7 | 0 | 7 |
| C. Cambio real que no es locación nueva | 6 | 0 | 6 |
| D. Locación partida | 2 | 0 | 2 |
| E. Locación de poco contraste | 0 | 2 | 2 |
| F. Error de etiqueta | 0 | 1 | 1 |
| **Total** | **21** | **7** | **28** |

Figuras: `ejemplos_por_categoria.png` (un ejemplo de cada tipo) y `categorias.png`.

**A. Borde del recorte (10).** Los 10 tienen el centro a menos de 20 px del borde. Son locaciones que el borde del recorte corta: el modelo ve solo un pedazo y lo marca más chico o no lo marca (4 perdidas, como `anelo_b14_e2_837`, una franja de 28 px), o marca un pedazo que no alcanza IoU 0,3 con la máscara (6 falsas alarmas, como `externa_b10_e14_891`). *Hipótesis:* sin el resto de la locación, el modelo no tiene la forma rectangular ni el contexto (camino, plataforma) que usa para reconocerla. Es el error más común y es un efecto del recorte, no del terreno: en un uso real se resolvería prediciendo con ventanas superpuestas.

**B. Nieve o nubes (7).** Manchas claras que aparecen en T2 y no en T1: seis en el bloque 12 de Añelo (`anelo_b12_e1`, `e3`, `e6` y `e13`, todos negativos) y una al final de un camino (`anelo_b10_e10_neg`). En los cuatro pares del bloque 12, T2 es de junio a octubre y T1, de noviembre a marzo; en `anelo_b10_e10_neg`, T1 es de mayo y T2 de diciembre. *Hipótesis:* nieve o nubes que la mediana mensual no llegó a filtrar; el modelo aprendió "aparece algo claro" y no distingue el material. *Prueba:* el índice de nieve NDSI = (B3 − B11) / (B3 + B11) de esos píxeles sube entre T1 y T2 en los cinco pares (de −0,41/−0,21 a −0,16/+0,12; `ndsi_falsas_alarmas.csv`), y en los dos más altos (+0,09 y +0,12) supera a todas las locaciones bien detectadas (mediana −0,14, máximo −0,07). No llega a 0,4, el valor de la nieve pura, así que es compatible con nieve parcial mezclada en la mediana del mes, no con nieve que cubra todo el mes. Las falsas alarmas del tipo C, en cambio, quedan entre −0,26 y −0,11, como las locaciones.

**C. Cambio real que no es locación nueva (6).** El modelo marca un cambio que existe, pero que no es una locación nueva: un camino nuevo entre tres locaciones (`externa_b06_e3_832`), la terminación de caminos donde va a empezar una locación (`externa_b08_e13_neg`, dos objetos), una pileta o instalación existente que se llenó de agua (`externa_b11_e15_neg`), una instalación nueva más chica que una locación, de uso no identificado (`anelo_b10_e5_652`) y una locación que ya existía en T1 y cambió de aspecto (`externa_b08_e13_664`). *Hipótesis:* desde el satélite, todo desmonte con ripio se parece; el modelo detecta "obra nueva" y la distinción con otras obras depende del tamaño y la forma, que en los bordes de una obra en curso todavía no están. Para el uso del proyecto son los errores menos graves: una persona los descarta al revisar la alerta, y la obra temprana es, de hecho, una señal anticipada.

**D. Locación partida (2).** En `externa_b05_e1_825` y `externa_b05_e4_895` la máscara marca dos plataformas pegadas como un solo objeto, y el modelo las separa con un hueco. Un pedazo empareja y el otro cuenta como falsa alarma. No es un error de detección: la locación está encontrada. Muestra un límite de la métrica por objeto.

**E. Locación de poco contraste (2).** `externa_b10_e14_887` y `externa_b09_e14_674`: en T2 la locación se ve, pero con poco contraste con el suelo, como si todavía no tuviera ripio (en la 674 se ve el camino en T1 y la locación aparece en T2). La probabilidad del modelo es casi 0 en esos píxeles. *Hipótesis:* el modelo depende del brillo del ripio compactado; un desmonte reciente sin ripio cambia poco la reflectancia. Son las dos únicas locaciones reales enteras que el modelo pierde.

**F. Error de etiqueta (1).** En `externa_b08_e12_648` (locación 648, Tecpetrol, primer pozo el 21/12/2020) la locación ya se ve en T1 (junio de 2020) con el mismo tamaño: por la regla del proyecto es fondo, y al validar correspondía correr el T1 a −12 meses. El modelo no marca nada, que es lo correcto, pero cuenta como perdida. No se corrigió en las métricas: arreglar solo las máscaras donde el modelo falla sesgaría el test a su favor (ver `resultados/test/test.md`).

**Resumen.** De las 7 locaciones "perdidas", 4 están cortadas por el borde y 1 es un error de etiqueta: **solo 2 locaciones enteras y reales se pierden**, las dos de poco contraste. De las 21 falsas alarmas, 6 son pedazos en el borde y 2 son locaciones partidas; las otras 13 son cambios reales del terreno (nieve, nubes, caminos, piletas), no ruido.

### Filtro de tamaño mínimo

Casi todas las falsas alarmas son manchas chicas, así que se probó descartar los objetos predichos de menos de cierta área. **El umbral se eligió con train + val, no con el test:** de las 141 locaciones de las máscaras de train + val, la más chica que entra entera en el recorte tiene 56 px; las 3 que tienen menos de 50 px están cortadas por el borde. Se usa 50 px (0,5 ha) y se aplica una sola vez al test (`filtro_tamano.csv`):

| Test | Filtro | IoU por píxel | VP | FP | FN | Precisión (obj.) | Recall (obj.) |
|---|---|---|---|---|---|---|---|
| Añelo | sin filtro | 0,771 | 39 | 11 | 2 | 0,780 | 0,951 |
| Añelo | objetos ≥ 50 px | 0,780 | 39 | 4 | 2 | **0,907** | 0,951 |
| Externo | sin filtro | 0,802 | 66 | 10 | 5 | 0,868 | 0,930 |
| Externo | objetos ≥ 50 px | 0,803 | 66 | 4 | 5 | **0,943** | 0,930 |

El filtro saca 13 de las 21 falsas alarmas (las 6 del borde, 4 de las 7 de nieve o nubes y 3 de los 6 cambios reales) **sin perder ninguna locación**. Es un post-procesamiento sin costo y la mejora más simple antes de un uso real. Las falsas alarmas que quedan son grandes: nieve extensa, la pileta, la locación existente que cambió y los pedazos de las locaciones partidas.

### Otras estrategias para reducir las falsas alarmas

**Umbral de probabilidad más estricto.** Un píxel es locación si la probabilidad es > 0,5. Subir el umbral no ayuda (`umbral_probabilidad.csv`): con 0,7–0,8 casi no cambia nada (en Añelo sale 1 falsa alarma) y con 0,9 o más la precisión **baja** y se pierden locaciones (Añelo: precisión 0,76 y recall 0,93 con 0,9). Las falsas alarmas tienen probabilidad máxima ~1,0: el modelo está tan seguro de ellas como de las locaciones, y un umbral más alto solo achica los bordes de todos los objetos y parte algunos en pedazos.

**Rectangularidad.** Se mide como el área del objeto dividida por el área del rectángulo mínimo (rotado) que lo encierra: 1 es un rectángulo perfecto. Todas las locaciones bien detectadas en test dan ≥ 0,80 y las falsas alarmas grandes de nieve y la pileta, 0,49 a 0,69, así que la idea tiene sentido. Pero el umbral debe elegirse con train + val, y ahí hay locaciones reales bastante irregulares: de las 124 que entran enteras en el recorte, la menos rectangular da 0,45 (percentil 5: 0,71). Con un umbral de 0,45, que no descarta ninguna locación de train + val, el filtro no saca ninguna falsa alarma más que el de tamaño. Con uno más agresivo (0,71, el percentil 5) saldrían las 3 falsas alarmas grandes irregulares (`anelo_b12_e6_neg`, `anelo_b12_e13_neg` y `externa_b11_e15_neg`) sin perder ninguna locación de test, pero a costa de descartar en principio ~5 % de las locaciones de forma irregular. Las manchas chicas dan rectangularidad ~1 (unos pocos píxeles siempre forman un rectángulo): para esas sirve el filtro de tamaño, no este.

**¿La red solo predice "manchones blancos"?** Se armó una línea de base sin aprendizaje: marcar los píxeles cuyo brillo visible (promedio de B2, B3 y B4) sube más que un umbral entre T1 y T2, con el filtro de 50 px. El umbral (0,10 de reflectancia) se eligió maximizando el IoU en train + val (`linea_base_brillo.csv`):

| Test | Modelo | IoU por píxel | Precisión (obj.) | Recall (obj.) |
|---|---|---|---|---|
| Añelo | "se aclaró" (línea de base) | 0,297 | 0,533 | 0,585 |
| Añelo | siamesa | 0,771 | 0,780 | 0,951 |
| Externo | "se aclaró" (línea de base) | 0,424 | 0,630 | 0,648 |
| Externo | siamesa | 0,802 | 0,868 | 0,930 |

Una línea de base más exigente, con reglas sobre el cambio de NDVI y BSI, filtros de nieve y agua y morfología, está en `resultados/linea_base/linea_base.md`: llega a 0,48 y 0,41 de IoU, lejos de la red igual. La red no es un detector de "aclarado": la línea de base tiene la mitad del IoU y encuentra 6 de cada 10 locaciones contra 19 de cada 20. Además, de los 10.036 píxeles de fondo que se aclaran en test, la red marca solo el 14 % (1.377). La red aprendió a ignorar la mayoría de los cambios claros (suelo, humedad, iluminación) y se equivoca con los que además se parecen a una locación: parches de nieve con bordes nítidos, una pileta, una obra temprana. A la vez depende del contraste: las dos locaciones que pierde son las de poco contraste (tipo E).

**Síntesis.** El post-proceso que funciona es el filtro de tamaño. El umbral de probabilidad y la rectangularidad, con umbrales elegidos sin mirar el test, no agregan nada. Lo que queda (nieve, obras) es lo que el modelo todavía no sabe distinguir, y el camino es agregar al entrenamiento negativos difíciles de ese tipo (*hard mining*), por ejemplo a partir de las detecciones sin registro del backtesting en bloques de train y val.

### Otros casos

**Índices (H1).** En la corrida preliminar (val fijo de 29 pares, CE con pesos) agregar NDVI, NDBI y BSI empeoraba mucho el IoU (0,541 contra 0,745). Con CE + Dice y K-fold por bloques quedan a la par del modelo sin índices (0,759 ± 0,069 contra 0,775 ± 0,052; `resultados/kfold/modelos.md`). *Hipótesis:* el empeoramiento era inestabilidad del entrenamiento con la CE con pesos (que con cualquier entrada llegaba temprano a su mejor época y después caía; `resultados/kfold/perdidas.md`) sumada al ruido de evaluar en un solo val chico, no un problema de los índices. Como se calculan con las mismas bandas que ya recibe la red, es esperable que no aporten: la red puede aprender esas combinaciones sola. Es el ejemplo más claro de por qué hizo falta el K-fold.

**Desbalance de clases.** La locación es ~0,3 % de los píxeles. Con cross entropy común el modelo pasó 30 épocas prediciendo todo fondo: es la solución que minimiza la pérdida cuando casi todo es fondo, con IoU de locación 0. Con pesos por clase ([1, 10]) empezó a aprender desde la primera época, y con CE + Dice, que mide directamente el solapamiento de la clase chica, mejoró ~0,07 de IoU y se volvió más estable (`resultados/kfold/perdidas.md`).

**Variantes indistinguibles.** Los 6 modelos dan entre 0,759 y 0,775 en el K-fold, con ~0,05 de desvío entre folds, y ninguna diferencia es significativa. *Hipótesis:* la tarea se ve hasta en RGB (una plataforma clara que aparece sobre la estepa), los modelos comparten arquitectura y pérdida, y con 159 pares el ruido tapa diferencias de 0,01–0,02. Además el modelo ya está al nivel del acuerdo entre etiquetadoras (IoU 0,75 en los 10 pares validados dos veces; `resultados/test/test.md`): con estas máscaras hay poco margen para que una variante se separe.

**Fold más difícil.** En el K-fold, el fold 0 (bloque 6 de Añelo) da 0,65–0,69 en los seis modelos, contra 0,73–0,82 de los demás. Es el fold con más locaciones (24 de 31 pares). No se analizó en detalle; como el patrón se repite en todos los modelos, apunta a algo del bloque (terreno o locaciones más difíciles) y no a un modelo en particular.

## Conclusiones

- **El modelo casi no pierde locaciones reales.** De los 7 falsos negativos, 4 son locaciones cortadas por el borde del recorte y 1 es un error de etiqueta: solo 2 locaciones enteras se pierden, ambas de poco contraste con el suelo.
- **Las falsas alarmas son, en su mayoría, cambios reales del terreno** (nieve o nubes, caminos, piletas, obras tempranas) y no ruido; el error más frecuente (tipo A) es un efecto del recorte, que se evitaría prediciendo con ventanas superpuestas.
- **El filtro de tamaño mínimo (50 px, elegido con train + val) es la mejora más simple:** elimina 13 de las 21 falsas alarmas sin perder ninguna locación. Un umbral de probabilidad más estricto o un filtro de rectangularidad no agregan mejoras.
- **La red no es un detector de aclarado:** una línea de base por umbral de brillo obtiene la mitad del IoU. Los errores que quedan son los cambios que se parecen a una locación, y el camino para reducirlos es entrenar con negativos difíciles de ese tipo (*hard mining*).

## Archivos

- `clasificacion.csv`: cada error con su categoría y comentario (clasificación visual).
- `errores.csv`: lo mismo, con área, centro y si toca el borde, generado por el notebook.
- `resumen_categorias.csv`, `ndsi_falsas_alarmas.csv`, `filtro_tamano.csv`: tablas de las secciones de arriba.
- `umbral_probabilidad.csv`, `rectangularidad.csv`, `linea_base_brillo.csv`: estrategias alternativas para reducir las falsas alarmas.
- `ejemplos_por_categoria.png`, `categorias.png`: figuras para el informe.
