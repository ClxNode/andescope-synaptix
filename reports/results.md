# Resultados · ANDESCOPE (SYNAPTIX)

Métrica oficial: `score = 1 − mean_v(RMSE_v / RMSE_clim_v)` sobre RH, T, U, V. **Mayor es mejor** (0 = climatología
horaria, 1 = perfecto). Validación local: corte temporal, entrena ≤ 15 jun 2024 y valida 16–30 jun 2024. Nunca se usa un
split aleatorio.

## Historial de submissions (leaderboard público de Kaggle)

| # | Modelo | Val. local | LB público |
|---|---|---|---|
| — | Baseline oficial (starter CNN) | 0.3377 (mejor época) | ≈0.40 (referencia del kickoff) |
| 1 | AndesUNet · base climatología · lags t±2 · 3 redes | 0.3487 (mejor época) | **0.47229** |
| 2 | AndesUNet · base climatología · lags t±3 · 5 redes | 0.3537 (mejor época) | 0.46846 |
| 3 | AndesUNet · **base GFS+relieve** · suavizado 3 h · 5 redes | 0.3607 (última época) | **0.49261** |
| 4 | Híbrido (GFS solo en T) · suavizado 3 h · 5 redes | 0.3650 (última época) | 0.49071 |
| 5 | Ensamble clim + GFS + híbrido · suavizado por variable · 13 redes | ≈0.384 | 0.49170 |
| 6 | Base GFS · suavizado por variable (5–7 h) · 5 redes | 0.3650 | 0.49003 |
| 7 | AndesUNet **grande** · base GFS · suavizado 3 h · 5 redes | 0.3747 | **0.49374** |
| 8 | Grande (5) + estándar (5) · base GFS · suavizado 3 h | — | 0.49655 |
| 9 | Notebook final: grande (10) + estándar (10) · base GFS · suavizado 3 h | 0.3833 (1 red por familia) | 0.49777 |
| 10 | grande (10) + estándar (10) + XL 128/96 (6) + XL2 128/128 (6) · base GFS · suavizado 3 h | 0.3990 (val. estacional jun, 1 red por familia) | 0.49926 |
| 13 | 85 % V9 + 15 % Kernel Ridge estacional (Mathias Quispe, `train/ANDESCOPE_V13.ipynb`) | — | 0.50316 |
| 14 | 70 % V9 + 30 % (Kernel Ridge + 25 % Ridge en T y U) (Mathias Quispe, `train/ANDESCOPE_V14.ipynb`) | — | **0.50590** |

"Mejor época" significa que el score se tomó en la mejor época de validación, lo que es optimista. Desde la v3 se reporta
la **última época**, que es exactamente el estado que se entrena y se envía.

## Lo que aprendimos (y cómo se decidió)

1. **El test es de otra estación (julio–agosto, época seca) que el train (febrero–junio).** La v1/v2 predecían la anomalía
   respecto de la climatología horaria de feb–jun y arrastraban ese sesgo. Al cambiar la base por **el GFS del mismo
   instante interpolado a 3 km más una corrección media por hora y píxel**, la estación la aporta el GFS de cada día. En
   una validación "estacional" (entrena ≤ mayo, valida junio completo) la base GFS ganó en las 4 variables (0.3567 vs
   0.3361), y en Kaggle subió de 0.472 a **0.493**.
2. **La validación de fines de junio no ve el cambio de estación.** Los miembros con base climatología (v4, v5)
   mejoraban esa validación pero empeoraban el leaderboard. Desde entonces solo se aceptan cambios con base GFS.
3. **Sobreajuste con OneCycle:** el score de validación cae en las últimas épocas (0.354 → 0.339 en 30 épocas). Por eso se
   pasó a 20 épocas y se mide la última época.
4. **Suavizado temporal:** el WRF es suave en el tiempo y el error por hora es en parte independiente. Un promedio
   [1/3, 1/3, 1/3] entre horas vecinas sube la validación ~+0.01 y se mantuvo en Kaggle. Los núcleos más anchos (5–7 h)
   ganaban en validación pero bajaban el leaderboard (v6), así que se descartaron.
5. **Artefacto de la data WRF a las 00 UTC:** en el train, la T media en Huaraz es 7.0 °C a 00 UTC frente a 13.3 °C a 23
   UTC y 12.1 °C a 01 UTC. El modelo lo aprende (es parte del objetivo de Kaggle) y el suavizado no toca esas horas. En
   el producto, la hora 00 UTC se reemplaza por el promedio de sus vecinas para no generar alertas falsas a las 19:00
   (corrección solo del producto, documentada en la API).
6. **Capacidad + ensambles:** con base GFS, la red más grande (enc 96 / base 64) sí ayuda (+0.014 en validación, LB 0.4937),
   y promediar familias distintas con base GFS suma más (LB 0.4966).
7. **Más familias (v10):** las redes XL (enc 128 / base 96) y XL2 (128 / 128) no superan a la grande por separado
   (validación estacional 0.3737 y 0.3736 frente a 0.3762), pero sumadas al ensamble suben la validación estacional de
   0.3898 a 0.3990 y el leaderboard de 0.49777 a **0.49926**. El suavizado de 0.33 sigue siendo el óptimo con 4 familias.

## Experimentos registrados

Todos están en [`experiments.csv`](experiments.csv) con su configuración completa. Destacados (validación 16–30 jun):

| Experimento | Score | Nota |
|---|---|---|
| unet_l3 / unet_l5_fut / unet_l7_fut | 0.3332 / 0.3491 / 0.3502 | horas futuras del GFS ayudan (mejor época) |
| l5_e30 vs l5_e18 (última época) | 0.3327 vs 0.3381 | menos épocas = menos sobreajuste |
| clim_std vs gfs_std (20 ép., última) | 0.3436 vs 0.3511 | base GFS mejor |
| clim_jun vs gfs_jun (valida junio completo) | 0.3361 vs 0.3567 | base GFS mucho mejor con cambio de estación |
| hybrid_std | 0.3582 | mejor en val, peor en LB |
| g_l5_big (+ suavizado 3 h) | 0.3619 (0.3715) | red grande con base GFS |
| g_l7 / g_l9 / g_l5_noise / g_l5_rmse / g_l5_e30 | 0.3486 / 0.3480 / 0.3507 / 0.3514 / 0.3470 | sin mejora |

## Producto

- El backend carga `models/andescope_ensemble.json` con `andescope.core.Predictor`, la misma clase que genera la
  submission en el notebook. El notebook verifica que la predicción del producto y la de la submission son idénticas.
- La inferencia de 48 h de pronóstico tarda pocos segundos en una RTX 3060 Laptop (ver `test_inference_seconds` en
  `results.json` para las 792 horas del test).
