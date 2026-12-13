# Curado de los negativos difíciles

Candidatos de las dos ideas de hard mining, mirados a ojo (`notebooks/curar_negativos.ipynb`):

| Origen | Candidatos | Negativos difíciles | Posibles locaciones sin registrar |
|---|---|---|---|
| Idea 2: lo que marca el modelo en train y val, lejos de todo pozo | 142 | 16 | 35 |
| Idea 1: manchas que aparecen en las imágenes mensuales (ya elegidas en la galería) | 24 | 24 | 1 (anotada aparte en `negativos_manuales.md`) |
| **Total** | | **40** (30 en train, 10 en val) | |

40 negativos difíciles son el 25 % de los 159 pares de train y val (meta: 20–30 %). Van en 11 bloques; el que más tiene es el 13 de train (9).

**Criterio:** va como negativo si en el círculo hay un cambio que no es una locación; no va si en T2 aparece un rectángulo claro (con o sin camino), una pileta, una obra que crece junto a una instalación, o si no se ve ningún cambio. Ante la duda, se descartó.

**Tipos de la idea 2:** nieve (3) y deshielo (1), instalación que ya existía con cambios adentro (5), camino o ducto nuevo (3), barda (1), suelo natural (1), médano (1) y un artefacto de la imagen (tono violeta en T2).

**Hallazgo:** de lo que el modelo marca sin pozo cerca en train y val, una cuarta parte (35 de 142) parecen **locaciones o piletas que no están en el padrón** (`posibles_positivos.csv`). Pueden ser locaciones de pozos perforados después de la fecha del padrón o instalaciones que no son pozos (baterías, plantas). En la muestra al azar de las detecciones sin registro de test (#22) no apareció ninguna; acá sí, porque estas son las más persistentes (aparecen en más meses). No se suman como negativos; si se confirman, se podrían sumar como positivos.

Se descartó también una familia de lenguas claras alargadas con una mancha nueva en la punta (bt_20, 53, 61, 208, 209, 224, 228, 231, 233, 280, 293, 319), probablemente una misma obra o cantera que avanza.

**Cómo se usan:** los pares están en `gs://vmseg-imagenes/pares/` con máscara vacía (todo fondo) y su índice aparte, `indice_negativos_dificiles.csv` (copia en `data/`). Solo entran al entrenamiento con `DatasetConfig(negativos_dificiles=True)` y no cambian los folds del K-fold: cada uno va al fold de su bloque.
