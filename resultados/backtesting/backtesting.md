# Backtesting (#26)

Modelo `modelo1_siamesa_6b_finetuning` corrido sobre el par (m − 6, m) de las imágenes mensuales, para m de 2019-07 a 2023-12 (paso 1).
Zonas: anelo, externa. Reglas en `src/vmseg/backtesting.py` (#18). Notebook: `notebooks/backtesting.ipynb`.

## Resumen

N = meses válidos seguidos con la locación capturada. "A tiempo" = anticipación ≥ 0. Las medianas incluyen las detecciones tardías (negativas);
la "confirmada" se cuenta desde el mes en que se completa la racha (cuando un usuario recibiría la alerta).

|   N | zona    |   locaciones |   a_tiempo_pct |   tarde_pct |   nunca_pct |   al_menos_1_mes_pct |   mediana_anticipacion |   mediana_anticipacion_confirmada |
|----:|:--------|-------------:|---------------:|------------:|------------:|---------------------:|-----------------------:|----------------------------------:|
|   2 | anelo   |           29 |         100    |        0    |        0    |                72.41 |                      2 |                                 1 |
|   2 | externa |           47 |          93.62 |        4.26 |        2.13 |                78.72 |                      2 |                                 1 |
|   1 | anelo   |           29 |         100    |        0    |        0    |                72.41 |                      2 |                                 2 |
|   1 | externa |           47 |          95.74 |        4.26 |        0    |                82.98 |                      2 |                                 2 |

## Locaciones (N = 2)

`meses_validos_antes`: meses con imagen válida en los 6 anteriores a la perforación. Una locación "tarde" o "nunca" con 0 o 1 se perdió por las nubes, no por el modelo (el equivalente a las imágenes desactualizadas de Ramachandran et al., 2024).

|   locacion_id | zona    | fecha_primer_pozo   | primera_deteccion   |   anticipacion | estado   | confirmacion   |   meses_validos_antes |
|--------------:|:--------|:--------------------|:--------------------|---------------:|:---------|:---------------|----------------------:|
|           617 | anelo   | 2019-07-15          | 2019-07             |              0 | a tiempo | 2019-08        |                     1 |
|           621 | anelo   | 2020-02-01          | 2019-08             |              6 | a tiempo | 2019-09        |                     6 |
|           634 | anelo   | 2020-05-22          | 2019-07             |             10 | a tiempo | 2019-08        |                     6 |
|           632 | anelo   | 2020-10-17          | 2019-08             |             14 | a tiempo | 2019-09        |                     6 |
|           664 | externa | 2020-10-31          | 2019-07             |             15 | a tiempo | 2019-08        |                     6 |
|           649 | externa | 2020-11-02          | 2020-09             |              2 | a tiempo | 2020-10        |                     6 |
|           637 | externa | 2020-11-06          | 2020-10             |              1 | a tiempo | 2020-11        |                     6 |
|           648 | externa | 2020-12-21          |                     |            nan | nunca    |                |                     6 |
|           652 | anelo   | 2021-01-17          | 2019-10             |             15 | a tiempo | 2019-11        |                     6 |
|           660 | externa | 2021-01-26          | 2020-12             |              1 | a tiempo | 2021-01        |                     6 |
|           674 | externa | 2021-02-10          | 2020-10             |              4 | a tiempo | 2020-11        |                     6 |
|           672 | externa | 2021-03-12          | 2021-02             |              1 | a tiempo | 2021-03        |                     6 |
|           675 | externa | 2021-03-13          | 2019-09             |             18 | a tiempo | 2019-10        |                     6 |
|           717 | anelo   | 2021-05-05          | 2019-10             |             19 | a tiempo | 2019-11        |                     6 |
|           703 | anelo   | 2021-06-04          | 2020-12             |              6 | a tiempo | 2021-01        |                     6 |
|           708 | externa | 2021-06-12          | 2021-05             |              1 | a tiempo | 2021-06        |                     6 |
|           720 | externa | 2021-06-13          | 2021-04             |              2 | a tiempo | 2021-05        |                     6 |
|           700 | externa | 2021-06-16          | 2020-12             |              6 | a tiempo | 2021-01        |                     6 |
|           721 | externa | 2021-06-22          | 2021-04             |              2 | a tiempo | 2021-05        |                     6 |
|           729 | externa | 2021-07-09          | 2021-06             |              1 | a tiempo | 2021-07        |                     6 |
|           687 | anelo   | 2021-08-05          | 2020-11             |              9 | a tiempo | 2020-12        |                     6 |
|           769 | anelo   | 2021-08-29          | 2021-07             |              1 | a tiempo | 2021-08        |                     6 |
|           736 | anelo   | 2021-09-07          | 2021-08             |              1 | a tiempo | 2021-09        |                     6 |
|           746 | anelo   | 2021-09-08          | 2021-05             |              4 | a tiempo | 2021-06        |                     6 |
|           730 | externa | 2021-09-11          | 2021-07             |              2 | a tiempo | 2021-08        |                     6 |
|           719 | externa | 2021-09-14          | 2021-04             |              5 | a tiempo | 2021-05        |                     6 |
|           734 | externa | 2021-11-19          | 2021-07             |              4 | a tiempo | 2021-08        |                     6 |
|           781 | anelo   | 2021-11-19          | 2021-11             |              0 | a tiempo | 2021-12        |                     6 |
|           753 | externa | 2021-11-23          | 2021-11             |              0 | a tiempo | 2021-12        |                     6 |
|           740 | externa | 2021-12-01          | 2021-08             |              4 | a tiempo | 2021-09        |                     6 |
|           766 | anelo   | 2021-12-03          | 2021-08             |              4 | a tiempo | 2021-09        |                     6 |
|           747 | externa | 2021-12-19          | 2021-12             |              0 | a tiempo | 2022-01        |                     6 |
|           762 | externa | 2022-01-02          | 2021-11             |              2 | a tiempo | 2021-12        |                     6 |
|           784 | externa | 2022-01-30          | 2022-02             |             -1 | tarde    | 2022-03        |                     6 |
|           748 | externa | 2022-01-30          | 2021-10             |              3 | a tiempo | 2021-11        |                     6 |
|           788 | anelo   | 2022-02-12          | 2021-12             |              2 | a tiempo | 2022-01        |                     6 |
|           818 | externa | 2022-03-10          | 2022-02             |              1 | a tiempo | 2022-03        |                     6 |
|           749 | anelo   | 2022-03-17          | 2021-11             |              4 | a tiempo | 2021-12        |                     6 |
|           757 | anelo   | 2022-03-26          | 2022-02             |              1 | a tiempo | 2022-03        |                     6 |
|           935 | externa | 2022-04-01          | 2023-06             |            -14 | tarde    | 2023-07        |                     6 |
|           832 | externa | 2022-04-04          | 2022-04             |              0 | a tiempo | 2022-05        |                     6 |
|           772 | externa | 2022-05-05          | 2022-01             |              4 | a tiempo | 2022-02        |                     6 |
|           811 | externa | 2022-05-19          | 2022-03             |              2 | a tiempo | 2022-04        |                     6 |
|           809 | anelo   | 2022-06-14          | 2022-06             |              0 | a tiempo | 2022-07        |                     6 |
|           794 | externa | 2022-06-14          | 2022-06             |              0 | a tiempo | 2022-07        |                     6 |
|           778 | externa | 2022-07-11          | 2022-06             |              1 | a tiempo | 2022-07        |                     6 |
|           785 | anelo   | 2022-07-21          | 2022-05             |              2 | a tiempo | 2022-06        |                     6 |
|           814 | externa | 2022-08-11          | 2022-03             |              5 | a tiempo | 2022-04        |                     6 |
|           825 | externa | 2022-08-23          | 2021-11             |              9 | a tiempo | 2021-12        |                     6 |
|           837 | anelo   | 2022-09-09          | 2022-07             |              2 | a tiempo | 2022-08        |                     6 |
|           838 | anelo   | 2022-09-11          | 2022-08             |              1 | a tiempo | 2022-09        |                     6 |
|           805 | externa | 2022-10-03          | 2022-09             |              1 | a tiempo | 2022-10        |                     6 |
|           852 | anelo   | 2022-10-09          | 2022-07             |              3 | a tiempo | 2022-08        |                     6 |
|           820 | externa | 2022-10-17          | 2022-08             |              2 | a tiempo | 2022-09        |                     6 |
|           875 | externa | 2022-11-19          | 2022-08             |              3 | a tiempo | 2022-09        |                     6 |
|           895 | externa | 2022-12-07          | 2022-05             |              7 | a tiempo | 2022-06        |                     6 |
|           848 | externa | 2022-12-19          | 2022-10             |              2 | a tiempo | 2022-11        |                     6 |
|           824 | externa | 2022-12-27          | 2022-12             |              0 | a tiempo | 2023-01        |                     6 |
|           868 | externa | 2023-01-23          | 2023-01             |              0 | a tiempo | 2023-02        |                     6 |
|           887 | externa | 2023-02-15          | 2023-02             |              0 | a tiempo | 2023-03        |                     6 |
|           835 | externa | 2023-03-19          | 2023-01             |              2 | a tiempo | 2023-02        |                     6 |
|           915 | externa | 2023-03-20          | 2022-06             |              9 | a tiempo | 2022-07        |                     6 |
|           871 | anelo   | 2023-04-19          | 2023-01             |              3 | a tiempo | 2023-02        |                     6 |
|           922 | anelo   | 2023-06-10          | 2023-06             |              0 | a tiempo | 2023-07        |                     6 |
|           840 | externa | 2023-06-18          | 2023-04             |              2 | a tiempo | 2023-05        |                     6 |
|           881 | anelo   | 2023-06-30          | 2023-04             |              2 | a tiempo | 2023-05        |                     6 |
|           929 | externa | 2023-07-04          | 2023-06             |              1 | a tiempo | 2023-07        |                     6 |
|           891 | externa | 2023-08-14          | 2023-04             |              4 | a tiempo | 2023-05        |                     6 |
|           938 | anelo   | 2023-08-27          | 2023-08             |              0 | a tiempo | 2023-09        |                     6 |
|           869 | externa | 2023-09-13          | 2023-05             |              4 | a tiempo | 2023-06        |                     6 |
|           890 | anelo   | 2023-09-29          | 2023-09             |              0 | a tiempo | 2023-10        |                     6 |
|           987 | externa | 2023-11-01          | 2023-09             |              2 | a tiempo | 2023-10        |                     6 |
|           927 | externa | 2023-11-13          | 2023-10             |              1 | a tiempo | 2023-11        |                     6 |
|           936 | anelo   | 2023-11-29          | 2023-03             |              8 | a tiempo | 2023-04        |                     6 |
|           908 | anelo   | 2023-11-29          | 2023-11             |              0 | a tiempo | 2023-12        |                     6 |
|          1044 | anelo   | 2023-11-30          | 2023-11             |              0 | a tiempo | 2023-12        |                     6 |

## Detecciones sin registro

Lugares (manchas agrupadas a menos de 100 m) sin ningún pozo del padrón completo a menos de 50 m. Lista completa con lon y lat en `detecciones_sin_registro.csv`.

| zona    |   lugares |   en_2_o_mas_meses |
|:--------|----------:|-------------------:|
| anelo   |       181 |                110 |
| externa |       214 |                101 |

## Archivos

- `resumen.csv`, `casos_n2.csv`, `casos_n1.csv`, `capturas.csv`
- `anticipacion.png`: distribución de la anticipación por zona (N = 2)
- `detecciones_sin_registro.csv` y `muestra_para_revisar.csv` (20 al azar, para el #22)

## Conclusiones

(completar)
