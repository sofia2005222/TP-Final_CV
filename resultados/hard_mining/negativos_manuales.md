# Negativos difíciles buscados a mano (hard mining, idea 1)

En vez de recorrer Google Earth, se buscaron en las mismas medianas mensuales de Sentinel-2 que ve el modelo, solo en los encuadres de `train` y `val` de Añelo (`notebooks/negativos_manuales.ipynb`, reglas en `src/vmseg/negativos_manuales.py`). Para cada mes *m* se comparó (*m* − 6, *m*) y se marcaron las manchas que aparecen: nieve (NDSI > 0,4 y NIR > 0,11 en T2), agua (NDWI > 0 en T2) o suelo que se aclara (brillo visible +0,05).

| Paso | Cantidad |
|---|---|
| Manchas (mes × mancha), 47 meses válidos | 28 731 (442 agua, 7 nieve, 28 282 suelo claro) |
| Lugares sin pozo a menos de 100 m ni candidato de la idea 2 a menos de 200 m, con un par válido | 7 695 (107 agua, 7 588 suelo claro) |
| Elegidos a ojo en la galería | **24** |

**Nieve:** las medianas mensuales casi no la dejan pasar (7 manchas en 4 años, ninguna quedó como candidato). Los 51 candidatos de julio y agosto de la idea 2 (`data/candidatos_negativos_dificiles.csv`) ya cubren la nieve.

**Criterio para elegir:** un cambio visible dentro del círculo, que no sea un rectángulo con camino (una locación) ni una instalación que crece; ante la duda, se descarta. Se buscó variedad de tipos.

| Tipo | Casos |
|---|---|
| río (brazos del Neuquén que cambian) | 8 |
| campo agrícola (cosecha o desmonte de una parcela) | 3 |
| cauce seco | 3 |
| camino | 3 |
| salitral | 2 |
| barda (sombras de invierno contra verano) | 2 |
| inundación de cultivos | 1 |
| picada | 1 |
| estacional (todo el paisaje se aclara de invierno a verano) | 1 |

El más parecido a una locación es el `id_galeria` 1940: una parcela rectangular desmontada en la zona de cultivos.

**Para el curado:** el candidato `id_galeria` 2378 (`anelo_b01_e15`, T1 2021-05, T2 2021-11; lon −68,6870, lat −38,4159) muestra en T2 un rectángulo claro con un camino: parece una **locación sin registrar**. No va como negativo; revisarlo y, si se confirma, sumarlo como positivo.

Archivos: `data/negativos_manuales.csv` (los 24, con las mismas columnas que los candidatos de la idea 2 más `tipo`, `mes`, `tipo_automatico` e `id_galeria`), `candidatos_manuales.csv` (los 7 695) y las galerías `galeria_agua.png` y `galeria_suelo_claro.png` (la última tanda mirada).
