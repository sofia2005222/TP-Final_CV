# Detección temprana de locaciones petroleras en Vaca Muerta 🛰️

**Español** · [English](README.en.md)

**Visión artificial sobre imágenes satelitales Sentinel-2:** una red siamesa detecta las locaciones
petroleras nuevas en Vaca Muerta **unos 2 meses antes de que empiece la perforación**, antes de que
aparezcan en los registros oficiales.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-4285F4?logo=googleearth&logoColor=white)
![Segmentación](https://img.shields.io/badge/U--Net-Segmentaci%C3%B3n%20de%20cambios-2E7D32)
![SAM](https://img.shields.io/badge/SAM-Etiquetado-6E56CF)

> I308 Visión Artificial · Universidad de San Andrés · 2026
> Informe completo: [PDF](informe/Informe_TPF_Barrena_Bottino_Paz.pdf) · [LaTeX](informe/informe.tex)

![Ejemplos del test externo](informe/figuras/ejemplos_portada.png)
<sub>Dos de los mejores casos del test externo (zona que el modelo nunca vio): la imagen antes (T1), después (T2), la locación nueva marcada a mano y la predicción del modelo.</sub>

## En resumen

- **Problema**: antes de perforar un pozo se desmonta un rectángulo de tierra (la *locación*) que se ve
  desde el satélite meses antes. Detectarla temprano es inteligencia de mercado para empresas de
  servicios, operadoras e inversores.
- **Enfoque**: segmentación de cambios entre dos fechas con una **U-Net siamesa** (encoder ResNet-34
  compartido) sobre 6 bandas de Sentinel-2. Dataset propio de 294 pares, con máscaras propuestas por
  **SAM** y validadas a mano en QGIS.
- **Generalización real**: el test incluye una zona de otras operadoras que nunca se usó para entrenar.

### Resultados

| Test | IoU por píxel | Recall por objeto | Precisión por objeto |
|---|---|---|---|
| Añelo (bloques no vistos) | 0,77 | 0,95 | 0,78 |
| Zona externa (otras operadoras) | 0,80 | 0,93 | 0,87 |

| Backtesting 2019–2023 | Detectadas a tiempo | Anticipación mediana |
|---|---|---|
| Añelo (29 locaciones) | 100 % | 2 meses |
| Zona externa (47 locaciones) | 94 % | 2 meses |

- El modelo queda al nivel del acuerdo entre etiquetadoras (IoU 0,75) y supera ampliamente a una línea de
  base de reglas multiespectrales sin aprendizaje (IoU 0,78–0,80 contra 0,41–0,48).
- Reentrenar con *negativos difíciles* baja las detecciones sin registro del backtesting de 395 a 141 y
  sigue detectando a tiempo las mismas locaciones.

![Red siamesa](informe/figuras/siamesa.png)

**Stack:** Python · PyTorch · segmentation_models_pytorch · Google Earth Engine · Segment Anything (SAM) ·
QGIS · Google Colab · Google Cloud Storage

**Equipo:** Sofía Bottino · Agustina Barrena · Bianca Paz

---

# Documentación completa

El vocabulario del proyecto está en [`GLOSSARY.md`](GLOSSARY.md).

## 1. Problema

Antes de perforar un pozo, la operadora desmonta un rectángulo de tierra, la **locación**, que se ve desde el satélite semanas o meses antes de la perforación. Queremos detectar automáticamente las locaciones **nuevas** en imágenes Sentinel-2 de Vaca Muerta y medir con cuánta anticipación respecto del inicio de perforación lo logramos.

Los registros oficiales ubican cada pozo como un punto y con demora, así que ver la locación antes da información que todavía no está publicada. Eso sirve como **inteligencia de mercado**: a las empresas de servicios (fractura, arena, agua) les permite prever la demanda y salir a buscar clientes; a las operadoras, seguir la actividad de la competencia en las áreas vecinas; y a inversores, analistas y transportistas, anticipar la producción. En la cuenca Permian (EE. UU.) ya se vende este tipo de alerta (*DirtWork Alert*, de Sourcewater); lo usamos solo como motivación, porque sus cifras no tienen revisión de pares.

**Formulación:** es un problema de **segmentación semántica de cambios** entre dos fechas.

- **Entrada:** un *par*, el mismo encuadre de 256 × 256 píxeles (2,56 km, 10 m/píxel) en dos imágenes mensuales, T1 (antes) y T2 (después), con 6 bandas cada una (B2, B3, B4, B8, B11, B12).
- **Salida:** una máscara con una clase por píxel: **fondo** o **locación nueva**, es decir, lo que apareció entre T1 y T2. Lo que ya estaba en T1 es fondo.
- **Uso:** corriendo el modelo mes a mes sobre el par (m − 6, m) se obtiene la primera detección de cada locación, que se compara con la fecha de inicio de perforación del registro oficial (**backtesting**).

**Estado del arte.** La referencia principal es Ramachandran et al. (2024, *Nature Communications*), que detectan locaciones en EE. UU. con imágenes submétricas de una sola fecha y estudian la generalización a cuencas nuevas; de ahí tomamos la zona de test externa y los criterios para comparar con un registro de pozos. Para la segmentación partimos de la U-Net (Ronneberger et al., 2015) y, para la detección de cambios en Sentinel-2, de las redes siamesas de Caye Daudt et al. (2018). Existe un modelo comercial de ESRI (*Well Pad Detection – Permian Basin*), pero requiere ArcGIS y no pudimos usarlo como línea de base.

## 2. Datos

| Fuente | Qué aporta |
|---|---|
| **Sentinel-2** (Google Earth Engine) | Una imagen por mes de enero de 2019 a diciembre de 2023: mediana de los píxeles despejados del mes, con nubes y sombras enmascaradas con Cloud Score+ (umbral 0,60). Dos zonas: Añelo (~30 × 33 km) y una zona externa a unos 40 km al sudoeste. 120 imágenes en total |
| **Padrón de pozos** (Secretaría de Energía, Capítulo IV, datos.gob.ar, CC-BY-4.0) | 3.453 pozos de Vaca Muerta no convencional, agrupados en 1.204 locaciones (pozos a menos de 60 m); da la ubicación y la fecha de inicio de perforación |

### Zonas y división espacial

La **Zona Añelo** (Loma Campana, Bandurria Sur, La Amarga Chica) es casi toda de YPF: 329 de sus 392 locaciones. Se divide en una grilla de 4 × 4 **bloques** de unos 7,5 km y **cada bloque entero** va a `train`, `val` o `test_anelo` (reparto cercano a 70/10/20 en locaciones, `data/zonas_estudio.json`). Así, encuadres vecinos, que son casi iguales, nunca quedan repartidos entre entrenamiento y test. La **Zona externa** (Fortín de Piedra, Aguada Pichana Este, La Calera) es de Tecpetrol, Total y Pluspetrol y es entera `test_externo`: nunca se usa para entrenar ni para elegir nada. Si solo testeáramos en Añelo, el modelo podría estar aprendiendo la forma de construir de una sola empresa.

Una **locación nueva** es la que tiene su primer pozo entre julio de 2019 y diciembre de 2023, así cada una tiene al menos 6 meses de imágenes previas. Son 172: 71 en `train`, 18 en `val`, 32 en `test_anelo` y 51 en `test_externo`.

### Pares

Cada bloque se cubre con una grilla fija de 4 × 4 **encuadres** de 256 × 256 px, solapados entre sí y sin cruzar el borde del bloque (256 en Añelo y 192 en la Zona externa; código en `src/vmseg/encuadres.py`).

- **Positivos:** uno por locación nueva, en el encuadre que la contiene, con **T1 = inicio de perforación − 6 meses** y **T2 = inicio + 1 mes**. Si en la validación la locación ya se veía en T1, el par se rearmó con T1 a 12 o 24 meses antes; si ya estaba en enero de 2019, la locación es **preexistente** (un error del padrón) y el par sale del dataset. Además sumamos a `train` y `val` 12 positivos de locaciones nuevas de otras formaciones (Centenario y Lotena).
- **Negativos:** encuadres sin ningún pozo nuevo del **padrón completo** (cualquier formación, `data/pozos_todos.csv`) entre T1 y 6 meses después de T2, con T2 = T1 + 7 meses. Así T1 y T2 caen en estaciones distintas y el modelo aprende que la humedad o la luz no son una locación. Se evitan los meses con pocas observaciones despejadas, y hay como máximo uno por encuadre.

El código está en `src/vmseg/armar_pares.py` (`python -m vmseg.armar_pares` genera `data/indice_pares.csv`).

### Etiquetado y validación

Las máscaras no se dibujan desde cero. **SAM** (`segment-geospatial`) propone el contorno sobre la imagen T2 entera, con el centro de cada locación nueva del padrón como clic (en una prueba con 20 locaciones dio 20 contornos correctos). Después cada una de nosotras validó los pares de sus bloques: una **revisión rápida** de T1, T2 y la caída de NDVI con la propuesta superpuesta (`python -m vmseg.revisar`), y la corrección en **QGIS** de los que hacía falta (`scripts/qgis_abrir_par.py`).

**Qué se marca:** solo lo que **apareció entre T1 y T2**. Toda locación nueva visible, esté o no en el padrón (incluidas las de pozos convencionales o de otras formaciones), y las piletas. Los **caminos** son fondo, porque a 10 m/píxel son demasiado finos. Lo que ya estaba en T1 es fondo.

Para estimar el ruido de las etiquetas, 10 pares los validó una segunda persona: el IoU entre etiquetadoras es 0,75.

### Dataset final

| Conjunto | Positivos | Negativos | Total | Uso |
|---|---|---|---|---|
| train + val | 91 | 68 | 159 | Entrenar y elegir el modelo (K-fold por bloques) |
| test Añelo | 28 | 24 | 52 | Desempeño en bloques nunca vistos de la misma zona |
| test externo | 45 | 38 | 83 | Generalización a otra zona y otras operadoras |

Las imágenes, los pares y los modelos están en el bucket `gs://vmseg-imagenes`. El padrón procesado está en `data/` (`locaciones_vaca_muerta.csv` es el archivo principal; se regenera con `data/armar_dataset.py`).

### Formato de un par

Por cada par hay tres GeoTIFF con la misma grilla (código en `src/vmseg/par.py`):

| Archivo | Contenido |
|---|---|
| `<id>_t1.tif`, `<id>_t2.tif` | 256 × 256 px, 6 bandas en orden B2, B3, B4, B8, B11, B12 (B11 y B12 remuestreadas de 20 a 10 m). Reflectancia `float32` en [0, 1], sin normalizar; `NaN` = sin dato. EPSG:32719 (UTM 19S) |
| `<id>_mask.tif` | `uint8`: 0 fondo, 1 locación nueva, 2 pileta nueva, 255 sin etiqueta (no cuenta en la pérdida ni en las métricas) |

La normalización (media y desvío por banda de los pares de entrenamiento) y los índices (NDVI, NDBI, BSI) se calculan al leer, en el Dataset. El índice `indice.csv` tiene una fila por par: `id`, `encuadre`, `locacion_id` (−1 en los negativos), `zona`, `bloque`, `split`, `mes_t1`, `mes_t2`, coordenadas, `validada`, `nota` y `responsable`.

## 3. Arquitecturas

Todas son U-Net con encoder ResNet-34 (`segmentation_models_pytorch`) y difieren en **cómo combinan las dos fechas** ([src/vmseg/siamesa.py](src/vmseg/siamesa.py)):

- **Siamesa (modelo principal, estilo FC-Siam-diff, Caye Daudt et al., 2018):** el **mismo encoder**, con los mismos pesos, procesa T1 y T2 por separado; el decoder recibe la **diferencia** de sus características en cada nivel. Lo que no cambió se cancela, y el encoder preentrenado sigue viendo una imagen por vez.
- **Fusión temprana (línea de base):** T1 y T2 se apilan como **12 canales** en una sola entrada, y la red tiene que aprender sola a compararlas.

Comparamos 6 variantes para las hipótesis:

| # | Modelo | Entrada | Encoder | Hipótesis |
|---|---|---|---|---|
| 1 | Siamesa | 6 bandas | ImageNet, fine-tuning | Modelo principal |
| 2 | Fusión temprana | 6 + 6 bandas | ImageNet, fine-tuning | H4: siamesa contra fusión |
| 3 | Siamesa | RGB | ImageNet, fine-tuning | H1: bandas |
| 4 | Siamesa | 6 bandas + NDVI, NDBI, BSI | ImageNet, fine-tuning | H1: bandas |
| 5 | Siamesa | 6 bandas | Desde cero | H2: transfer learning |
| 6 | Siamesa | 6 bandas | Congelado (primera capa entrenable) | H2: transfer learning |

Para usar los pesos de ImageNet con 6 bandas, cada banda RGB toma el peso de su color en la primera capa, y las infrarrojas arrancan con el promedio de los tres. Los modelos predicen **2 clases**: las piletas se marcan en las máscaras, pero al entrenar y evaluar cuentan como locación, porque están sobre ella.

**Hipótesis:** H1, agregar infrarrojo a RGB mejora la detección; H2, partir de ImageNet rinde más que entrenar desde cero, y ajustar el encoder más que congelarlo; H3, el desempeño cae en la zona externa; H4, la siamesa supera a la fusión temprana.

## 4. Pérdida y entrenamiento

La locación ocupa ~0,3 % de los píxeles: con cross entropy sola, el modelo predecía todo fondo. Comparamos cuatro pérdidas con K-fold sobre el modelo 1 ([resultados/kfold/perdidas.md](resultados/kfold/perdidas.md)):

| Pérdida | IoU de locación en val (media ± desvío, 5 folds) |
|---|---|
| Cross entropy con pesos [1, 10] | 0,720 ± 0,030 |
| **CE + Dice (elegida)** | **0,787 ± 0,038** |
| CE + Lovász | 0,788 ± 0,034 |
| CE + Dice + Lovász | 0,789 ± 0,033 |

Dice y Lovász optimizan directamente la superposición, así que no les afecta el desbalance. Elegimos CE + Dice por ser la más simple con el mismo rendimiento.

**Entrenamiento:** AdamW (lr 10⁻³, weight decay 10⁻⁴), `ReduceLROnPlateau` (factor 0,5, paciencia 5), batch 8, 50 épocas. Aumento de datos: giros y rotaciones de 90°, iguales para T1, T2 y la máscara, sin cambios de brillo ni color para no alterar los valores físicos de las bandas. Cada canal se estandariza con los pares de entrenamiento.

**K-fold por bloques:** train + val (159 pares) se reparte en 5 folds, con cada bloque entero en un solo fold (`src/vmseg/kfold.py`). Se reporta el IoU de locación en validación como media ± desvío de los 5 folds.

**Modelo final:** el elegido se reentrena con los 159 pares, sin validación, durante la mediana de las mejores épocas de sus folds, y se guarda con su media y desvío de normalización en `gs://vmseg-imagenes/modelos/final/`.

## 5. Métricas

- **Por píxel:** IoU y F1 de la clase locación, y matriz de confusión.
- **Por objeto** (como Ramachandran et al., 2024): cada componente conexo es un objeto, y una predicción acierta si su IoU con una locación real es ≥ 0,3 (emparejamiento greedy). De ahí salen la **precisión** y el **recall** por objeto. Código: [src/vmseg/metricas.py](src/vmseg/metricas.py).
- Las diferencias entre modelos y zonas se evalúan con intervalos del 95 % por bootstrap sobre los pares.

**Backtesting** ([src/vmseg/backtesting.py](src/vmseg/backtesting.py)):

- **Casos:** solo las locaciones nuevas de `test_anelo` y `test_externo` (el modelo ya vio las de train y val), sin las preexistentes.
- **Predicción del mes *m*:** el modelo se corre sobre el par (*m* − 6, *m*) de las imágenes mensuales.
- **Locación capturada:** el punto del padrón cae dentro de un objeto predicho agrandado 50 m (criterio de Ramachandran et al.).
- **Primera detección:** el primero de 2 meses seguidos con imagen válida en que la locación queda capturada.
- **Anticipación** = mes de inicio de perforación − mes de primera detección; es negativa si la detección llega tarde. Se reporta el % detectado a tiempo, tarde o nunca, y la mediana de la anticipación.
- **Detecciones sin registro:** objetos predichos que no contienen ninguna boca de pozo del padrón completo. Revisamos a ojo una muestra de 20.

## 6. Resultados

**Elección del modelo (K-fold, 159 pares):** los 6 modelos dan entre 0,759 y 0,775 de IoU, sin diferencias significativas; con este tamaño de dataset H1 y H2 no se distinguen. Elegimos el **modelo 1** (mejor media y más estable) y lo reentrenamos con los 159 pares ([resultados/kfold/modelos.md](resultados/kfold/modelos.md)).

**Test** ([resultados/test/test.md](resultados/test/test.md)):

| Modelo | Test | IoU por píxel | Recall por objeto | Precisión por objeto |
|---|---|---|---|---|
| 1 · siamesa | Añelo | 0,77 | 0,95 | 0,78 |
| 1 · siamesa | Externo | 0,80 | 0,93 | 0,87 |
| 2 · fusión temprana | Añelo | 0,74 | 0,90 | 0,74 |
| 2 · fusión temprana | Externo | 0,72 | 0,87 | 0,85 |

- **H3 (¿empeora en otra zona?): no.** La diferencia entre Añelo y la zona externa no es significativa.
- **H4 (¿la siamesa es mejor?): sí, en la zona externa** (+0,08 de IoU, intervalo [+0,04; +0,12]); en Añelo empatan.
- El modelo queda al nivel del acuerdo entre nosotras al etiquetar (IoU 0,75).

**Línea de base sin aprendizaje** ([resultados/linea_base/linea_base.md](resultados/linea_base/linea_base.md)): reglas multiespectrales (brillo, NDVI, BSI, y filtros de nieve y agua) con los umbrales elegidos en train + val llegan a un IoU de 0,48 en Añelo y 0,41 en la zona externa, contra 0,78 y 0,80 de la siamesa con el mismo filtro: el aporte viene de lo que la red aprende.

**Análisis de errores** ([resultados/errores/errores.md](resultados/errores/errores.md)): el error principal son las falsas alarmas: locaciones cortadas por el borde del recorte, nieve o nubes en T2, piletas que se llenan de agua y caminos nuevos. Descartar los objetos de menos de 50 px sube la precisión por objeto a 0,91 en Añelo y 0,94 en la zona externa, sin perder ninguna locación. Subir el umbral de probabilidad o filtrar por forma no ayuda, y una línea de base que solo marca los píxeles que se aclaran da un IoU de 0,30–0,42: la red no está simplemente detectando manchas claras.

**Ventanas superpuestas** ([resultados/ventanas/ventanas.md](resultados/ventanas/ventanas.md)): prediciendo cada encuadre con 128 px de contexto (9 ventanas que se solapan), se resuelven la mayoría de las locaciones cortadas por el borde: el recall por objeto sube a 0,98 en Añelo y 0,96 en la zona externa, con la misma precisión.

**Backtesting, 2019–2023, mensual** ([resultados/backtesting/backtesting.md](resultados/backtesting/backtesting.md)):

| Zona | Locaciones | Detectadas a tiempo | Al menos 1 mes antes | Anticipación mediana |
|---|---|---|---|---|
| Añelo | 29 | 100 % | 72 % | 2 meses |
| Externa | 47 | 94 % | 79 % | 2 meses |

El modelo detecta las locaciones nuevas típicamente **unos 2 meses antes del inicio de perforación**. Los pocos casos que fallan parecen errores del padrón (una locación preexistente sin marcar y una ampliada). El backtesting deja además 395 detecciones sin registro; en una muestra al azar de 20, ninguna resultó una locación sin registrar: 14 son cambios naturales (bardas que se aclaran en invierno, ríos y embalses), 4 son otra infraestructura y 2 son errores.

**Negativos difíciles** ([resultados/hard_mining/curado.md](resultados/hard_mining/curado.md), [resultados/negativos_dificiles/evaluacion.md](resultados/negativos_dificiles/evaluacion.md)): buscamos cambios que se parecen a una locación sin serlo, solo en train y val de Añelo, por dos vías (lo que el modelo marca lejos de todo pozo y manchas de nieve, agua o suelo claro en las imágenes mensuales), y quedaron 40 pares con máscara vacía. Reentrenando con ellos (mismos folds):

| | Modelo original | Con negativos difíciles |
|---|---|---|
| Test Añelo: IoU · falsas alarmas | 0,77 · 11 | 0,81 · 6 |
| Test externo: IoU · falsas alarmas | 0,80 · 10 | 0,77 (significativo) · 8 |
| Backtesting: a tiempo · mediana | 73 de 76 · 2 meses | 73 de 76 · 2 meses |
| Backtesting: detecciones sin registro | 395 | **141** |

Detecta a tiempo las mismas locaciones con casi dos tercios menos de falsas alarmas, también en la zona externa, a cambio de 0,03 de IoU fuera de Añelo. Para segmentar, el original es algo mejor; para un sistema de alertas, el reentrenado (`siamesa_hn` en el bucket). Además, 35 de las 142 manchas más persistentes de train y val parecen locaciones o piletas que no están en el padrón ([resultados/hard_mining/posibles_positivos.csv](resultados/hard_mining/posibles_positivos.csv)).

## 7. Decisiones de diseño

Las decisiones que tomamos en el camino, con su porqué. Las alternativas descartadas están en el historial del repo.

| Decisión | Por qué |
|---|---|
| **Backtesting histórico 2019–2023**, no detección en tiempo real | En tiempo real no habría contra qué validar. Con las fechas del padrón se puede medir qué porcentaje se detecta y con cuánta anticipación |
| **Sentinel-2**, no imágenes pagas de alta resolución | Es gratis, tiene archivo desde 2017 y revisita cada 5 días; el backtesting necesita una serie mensual larga, que con Planet o Maxar no está a nuestro alcance. Neuquén es árido y tiene pocas nubes. Costo: una locación ocupa solo 5–25 píxeles y no se distinguen tanques |
| **Google Earth Engine** para las imágenes | La mediana mensual con Cloud Score+ es un procedimiento estándar de su catálogo y teníamos créditos de Google Cloud. Planetary Computer obligaba a calcular la mediana en la máquina propia, y Copernicus Browser es manual (inviable para 60 meses × 2 zonas) |
| **Modelo bitemporal** (par T1/T2 con máscara de cambio), no segmentar una sola fecha | Responde directo a la pregunta (dónde *apareció* una locación) y descarta por construcción lo que ya existía: locaciones viejas, canteras, el pueblo y las preexistentes que el padrón marca como nuevas. Lo sugirió el profesor. Hacer los dos enfoques duplicaba el etiquetado, y ChangeFormer u otros transformers eran más riesgosos que lo visto en la materia |
| **Siamesa como modelo principal**, fusión temprana como línea de base | La siamesa mantiene el encoder preentrenado viendo una fecha por vez con sus 6 bandas, así que la pregunta de transfer learning (H2) conserva el sentido |
| **Clases: fondo y locación**, sin caminos | A 10 m/píxel los caminos son demasiado finos. Las piletas se marcaron como clase aparte, pero se cuentan como locación porque están sobre ella y casi no aparecieron |
| **Máscaras propuestas por SAM y validadas a mano**, en todos los splits | Los puntos del padrón solo indican dónde buscar, nunca son la etiqueta. La versión 1 entrenaba con etiquetas débiles (un disco alrededor de cada pozo), que no dan la forma de la locación |
| **División espacial por bloques + zona de test externa** | Repartir al azar pondría encuadres casi iguales en train y test e inflaría las métricas. La zona externa, de otras operadoras, mide la generalización (H3) |
| **Fecha de referencia: inicio de perforación**, no primera producción | La primera producción del padrón a veces aparece antes de que termine el pozo, lo que no tiene sentido físico: probablemente es el primer mes declarado en el sistema |

## 8. Trabajo futuro

- **Falsas alarmas:** buscar negativos difíciles también fuera de Añelo, para no perder IoU en zonas nuevas, y aplicar una máscara de cuerpos de agua.
- **Más positivos:** confirmar las 35 posibles locaciones fuera del padrón y sumarlas al entrenamiento.
- **Modelo:** encoders preentrenados en imágenes satelitales o DINOv3, y una pérdida robusta al ruido de etiquetas.
- **Uso:** correr el backtesting con ventanas superpuestas y el filtro de 50 px, comparar con el modelo de ESRI, llevarlo a otras cuencas y correrlo mes a mes como servicio de alertas.

## 9. Cómo correrlo

```
pip install -e .
pytest
```

Los datos pesados (imágenes, pares y modelos) están en el bucket `gs://vmseg-imagenes`. Los notebooks corren en Colab con GPU, en este orden:

1. `notebooks/entrenar_kfold.ipynb`: comparación de pérdidas y de los 6 modelos.
2. `notebooks/entrenar_final.ipynb`: modelos finales.
3. `notebooks/evaluar_test.ipynb`: evaluación en los dos test.
4. `notebooks/analisis_errores.ipynb`: análisis de errores.
5. `notebooks/backtesting.ipynb`: backtesting.
6. Negativos difíciles: `scripts/hard_mining_backtesting.py` (candidatos del modelo en train y val), `notebooks/negativos_manuales.ipynb` (búsqueda en las imágenes mensuales), `notebooks/curar_negativos.ipynb` (curado y subida), `notebooks/entrenar_negativos_dificiles.ipynb` (K-fold sin y con, y modelo final) y `notebooks/evaluar_negativos_dificiles.ipynb` (test y backtesting).

La línea de base y las ventanas superpuestas se corren con `scripts/linea_base_indices.py` y `scripts/ventanas_superpuestas.py`.

Para regenerar los pares desde las imágenes mensuales (requiere credenciales de Earth Engine):

```
python -m vmseg.armar_pares                   # data/indice_pares.csv
python -m vmseg.generar_pares recortar        # T1, T2 y máscara sin etiquetar
python -m vmseg.generar_pares subir           # al bucket
# máscaras propuestas con SAM: notebooks/proponer_pares_colab.ipynb (Colab con GPU)
python -m vmseg.generar_pares bajar           # trae las propuestas y la caída de NDVI
python -m vmseg.revisar <carpeta_de_pares>    # revisión rápida antes de QGIS
```

## 10. Estructura del repo

```
README.md        este documento
GLOSSARY.md      vocabulario del proyecto
informe/         informe final (LaTeX) y sus figuras
src/vmseg/       código: pares, dataset, modelos, entrenamiento, métricas, backtesting
notebooks/       entrenamiento, evaluación, análisis de errores, backtesting y negativos difíciles (Colab)
scripts/         validación de pares en QGIS, figuras del informe, línea de base, ventanas y hard mining
tests/           pruebas (pytest)
data/            padrón procesado, zonas de estudio, índice de pares y correcciones
resultados/      tablas y figuras de cada experimento
```
