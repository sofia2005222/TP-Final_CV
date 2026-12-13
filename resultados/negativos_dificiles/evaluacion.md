# Evaluación del modelo con negativos difíciles en test y backtesting (#66)

Modelo **actual** (`modelo1_siamesa_6b_finetuning`, 159 pares, el del informe) contra el **nuevo** (`siamesa_hn`, 159 pares + 40 negativos difíciles de Añelo, #65), con las mismas reglas que #21 y #26. Notebook: `notebooks/evaluar_negativos_dificiles.ipynb`; métricas en `src/vmseg/comparar_modelos.py`. Intervalos del 95 % con bootstrap sobre pares (B = 2000); la diferencia entre modelos, con bootstrap pareado (los mismos pares remuestreados en los dos).

## Test (clase locación)

| Test | Filtro | Modelo | IoU [IC 95 %] | VP | FP | FN | Precisión | Recall | Píxeles en pares sin locación |
|---|---|---|---|---|---|---|---|---|---|
| Añelo (52) | no | actual | 0,771 [0,683; 0,845] | 39 | 11 | 2 | 0,78 | 0,95 | 1 162 |
| | | nuevo | 0,807 [0,753; 0,857] | 38 | 6 | 3 | 0,86 | 0,93 | 72 |
| | ≥ 50 px | actual | 0,780 [0,690; 0,853] | 39 | 4 | 2 | 0,91 | 0,95 | 1 019 |
| | | nuevo | 0,807 [0,753; 0,857] | 38 | 4 | 3 | 0,91 | 0,93 | 72 |
| Externa (83) | no | actual | 0,802 [0,746; 0,851] | 66 | 10 | 5 | 0,87 | 0,93 | 150 |
| | | nuevo | 0,774 [0,715; 0,828] | 65 | 8 | 6 | 0,89 | 0,92 | 115 |
| | ≥ 50 px | actual | 0,803 [0,745; 0,852] | 66 | 4 | 5 | 0,94 | 0,93 | 115 |
| | | nuevo | 0,771 [0,709; 0,827] | 64 | 4 | 7 | 0,94 | 0,90 | 106 |

**Diferencia de IoU, nuevo − actual (bootstrap pareado):**

| Test | Filtro | Diferencia | IC 95 % | ¿Significativa? |
|---|---|---|---|---|
| Añelo | no | +0,036 | [−0,030; +0,134] | no |
| Añelo | ≥ 50 px | +0,027 | [−0,037; +0,125] | no |
| Externa | no | **−0,028** | [−0,051; −0,010] | **sí** |
| Externa | ≥ 50 px | **−0,032** | [−0,057; −0,013] | **sí** |

**Lectura:**

- **En Añelo bajan las falsas alarmas:** de 11 a 6 objetos (precisión 0,78 → 0,86) y de 1 162 a 72 píxeles marcados en los pares sin locación (−94 %). El IoU sube (+0,04), pero no de forma significativa. Con el filtro de 50 px las dos versiones empatan en precisión (0,91): el filtro ya sacaba casi todas las falsas alarmas de Añelo.
- **En la zona externa empeora:** el IoU baja 0,03, y es significativo (el intervalo no contiene el 0); las falsas alarmas casi no cambian (10 → 8) y se pierde 1 locación (2 con el filtro).
- **Interpretación:** los 40 negativos difíciles son todos de Añelo. El modelo aprende a no marcar esos cambios (nieve, río, caminos, bardas) allí, pero se vuelve más conservador: en la zona externa, con otro paisaje y otras operadoras, dibuja las locaciones más chicas o pierde alguna. Coincide con lo que insinuaba el K-fold (#65): mismo IoU y recall 0,92 → 0,90.
- **En test**, entonces, hay un compromiso: menos falsas alarmas en Añelo a cambio de un IoU algo peor en la zona externa. El backtesting (abajo) muestra qué pesa más para el uso real.

## Backtesting

El modelo nuevo, con las mismas reglas que #26 (N = 2, par (m − 6, m), 2019-07 a 2023-12, encuadres de test), contra los resultados del actual en `resultados/backtesting/` (la inferencia es determinística).

| Zona | Modelo | A tiempo | Tarde | Nunca | ≥ 1 mes antes | Mediana (desde la confirmación) | Detecciones sin registro (en 2 o más meses) |
|---|---|---|---|---|---|---|---|
| Añelo (29) | actual | 29 (100 %) | 0 | 0 | 72 % | 2 (1) meses | 181 (110) |
| | nuevo | 28 (97 %) | 1 | 0 | 72 % | 2 (1) meses | **50 (35)** |
| Externa (47) | actual | 44 (94 %) | 2 | 1 | 79 % | 2 (1) meses | 214 (101) |
| | nuevo | 45 (96 %) | 1 | 1 | 81 % | 2 (1) meses | **91 (58)** |
| **Total (76)** | actual | 73 (96 %) | | | | | **395** |
| | nuevo | 73 (96 %) | | | | | **141 (−64 %)** |

**Lectura:**

- **Detecta lo mismo y casi con la misma anticipación:** 73 de 76 a tiempo en los dos, y mediana de 2 meses (1 desde la confirmación). De las 13 locaciones que cambian (`backtesting_cambios.csv`), 9 se detectan un mes más tarde y 4 un mes antes; una de Añelo pasa de detectarse el mismo mes de la perforación a un mes tarde, y una de la zona externa, al revés.
- **Las detecciones sin registro bajan a un tercio:** de 395 a 141 lugares (−64 %). Bajan en Añelo (181 → 50, −72 %), donde se buscaron los negativos, **y también en la zona externa** (214 → 91, −57 %), que el modelo nunca vio: lo que aprendió para no marcar nieve, agua o caminos sí generaliza. Lo que no generaliza del todo es el dibujo de las locaciones (el IoU por píxel de la zona externa baja 0,03 en test).

## Conclusión

- Para **segmentar** (dibujar bien cada locación), el modelo actual es algo mejor fuera de Añelo.
- Para el **uso real** (una alerta temprana de locaciones nuevas), el modelo con negativos difíciles es mejor: avisa a tiempo de las mismas 73 de 76 locaciones, con la misma anticipación típica, y con casi dos tercios menos de falsas alarmas, también en la zona que nunca vio.
- El modelo actual sigue siendo el de las hipótesis (H1–H4) del informe; el reentrenamiento se presenta como la mejora para el sistema de alertas. Para no perder IoU fuera de Añelo, los negativos difíciles deberían buscarse en más zonas.

## Archivos

- `test_metricas.csv`, `test_diferencias.csv`: test, con y sin filtro.
- `backtesting_comparacion.csv`, `backtesting_cambios.csv`, `backtesting_casos_n2.csv`, `backtesting_capturas.csv`, `backtesting_detecciones_sin_registro.csv` (con lon y lat): backtesting del modelo nuevo.
