# Comparación de los seis modelos

**Objetivo.** Poner a prueba las hipótesis H1 (bandas), H2 (transfer learning) y H4 (arquitectura) y elegir el modelo final.

**Configuración.** Dataset final (294 pares validados). Validación cruzada por bloques sobre `train` + `val` (159 pares, 91 con locación nueva): 5 folds de 31 a 33 pares, con cada bloque entero en un solo fold. Los seis modelos se entrenan igual: CE + Dice (ver `perdidas.md`), 50 épocas, AdamW (lr 10⁻³), `ReduceLROnPlateau` (factor 0,5, paciencia 5), batch 8, giros y rotaciones de 90°. Los conjuntos de test no se usan. Notebook: `notebooks/entrenar_kfold.ipynb`.

**Métrica.** IoU de la clase locación en el fold de validación, en la mejor época y como promedio de las últimas 10 épocas (más estable). Se reporta media ± desvío de los 5 folds.

## Resultados

| Modelo | Arquitectura | Entrada | Encoder | IoU val (mejor época) | IoU val (promedio últimas 10) | Mejores épocas por fold |
|---|---|---|---|---|---|---|
| **1** | **Siamesa** | **6 bandas** | **ImageNet, fine-tuning** | **0,775 ± 0,052** | **0,747 ± 0,049** | 48, 42, 31, 42, 40 |
| 2 | Fusión temprana | 6 + 6 bandas | ImageNet, fine-tuning | 0,761 ± 0,051 | 0,736 ± 0,047 | 40, 46, 30, 21, 34 |
| 3 | Siamesa | RGB | ImageNet, fine-tuning | 0,763 ± 0,060 | 0,715 ± 0,074 | 33, 40, 6, 50, 27 |
| 4 | Siamesa | 6 bandas + NDVI, NDBI, BSI | ImageNet, fine-tuning | 0,759 ± 0,069 | 0,736 ± 0,072 | 16, 34, 40, 36, 45 |
| 5 | Siamesa | 6 bandas | Desde cero | 0,759 ± 0,052 | 0,731 ± 0,052 | 32, 44, 37, 49, 39 |
| 6 | Siamesa | 6 bandas | ImageNet, congelado | 0,760 ± 0,063 | 0,734 ± 0,056 | 33, 44, 30, 47, 25 |
| LB | Reglas multiespectrales (sin aprendizaje) | ΔBrillo, ΔNDVI, ΔBSI, NDSI y NDWI | — | 0,356 ± 0,123 | — | — |

LB es la línea de base sin aprendizaje (`resultados/linea_base/linea_base.md`): reglas sobre el cambio de brillo, NDVI y BSI, filtros de nieve y agua, morfología y objetos ≥ 50 px, con los umbrales elegidos en los otros cuatro folds. No tiene épocas.

IoU de validación (mejor época) por fold. Los folds son los mismos en los seis modelos, así que las filas se comparan directamente:

| Fold | Bloques | Pares val (con locación) | 1 | 2 | 3 | 4 | 5 | 6 | LB |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 | 31 (24) | 0,685 | 0,688 | 0,687 | 0,648 | 0,683 | 0,652 | 0,282 |
| 1 | 0, 4, 5 | 33 (14) | 0,783 | 0,744 | 0,820 | 0,739 | 0,729 | 0,757 | 0,332 |
| 2 | 1, 9 | 31 (19) | 0,790 | 0,783 | 0,711 | 0,784 | 0,780 | 0,792 | 0,528 |
| 3 | 11, 13 | 31 (17) | 0,804 | 0,765 | 0,798 | 0,803 | 0,801 | 0,800 | 0,212 |
| 4 | 2, 7, 8 | 33 (17) | 0,816 | 0,825 | 0,803 | 0,823 | 0,803 | 0,801 | 0,426 |

Los folds no coinciden con los de `perdidas.md`: con el dataset final cambió el reparto de bloques. Por eso el modelo 1 da 0,775 acá y 0,787 allá.

## Conclusiones

- **El modelo 1 (siamesa, 6 bandas, fine-tuning) tiene la mejor media**, pero las diferencias con los otros cinco son chicas: de 0,012 a 0,016 de IoU, menos que el desvío entre folds (~0,05). Comparando fold por fold, el modelo 1 le gana a cada uno en 3 a 5 de los 5 folds, pero ninguna diferencia es significativa (prueba *t* pareada con 4 grados de libertad: *t* entre 0,6 y 2,3, contra 2,78 necesario para *p* < 0,05). **Con 159 pares, los seis modelos no se pueden distinguir.**
- **Los seis modelos superan por mucho a la línea de base sin aprendizaje** (0,356 ± 0,123): en cada fold, por 0,18 a 0,59 de IoU. Lo que separa a la red de unas reglas físicas con umbrales ajustados en los mismos datos es lo aprendido, no la información de entrada.
- **H4 (siamesa contra fusión temprana):** la siamesa queda arriba (+0,015, gana en 3 de 5 folds), pero dentro del ruido.
- **H1 (bandas):** RGB llega a una media parecida, pero es el menos estable: tiene el peor promedio de las últimas 10 épocas (0,715 ± 0,074), y en el fold 2 alcanza su mejor época en la 6 y después cae a ~0,61. Agregar índices (modelo 4) no cambia el resultado; como se calculan con las mismas bandas que ya recibe la red, no aportan información nueva. En una corrida preliminar con validación fija y CE con pesos los índices daban 0,541: aquella caída era inestabilidad del entrenamiento, no un efecto de los índices.
- **H2 (transfer learning):** fine-tuning, desde cero y congelado dan casi lo mismo (0,775, 0,759 y 0,760). Es coherente con que ImageNet son fotos RGB de otro dominio: sus filtros aportan poco frente a imágenes multiespectrales vistas desde arriba.
- **El fold 0 (bloque 6) es el más difícil para todos los modelos** (0,65 a 0,69): es el fold con más locaciones (24 de 31 pares).
- **Modelo final: el modelo 1**, por tener la mejor media y el mejor promedio de las últimas 10 épocas. Se reentrena con los 159 pares durante 42 épocas (la mediana de sus mejores épocas) y se evalúa en los conjuntos de test (`resultados/test/test.md`).

## Archivos

- `<modelo>/resultado.json`: configuración, media y desvío, y el resumen de cada fold.
- `<modelo>/fold<i>/curvas.png`: pérdida por iteración, pérdida por época e IoU de locación por época.
