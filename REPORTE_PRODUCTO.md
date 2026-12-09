# Reporte del producto · SYNAPTIX — ANDESCOPE

**Integrantes:** [Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4]
**Producto:** se ejecuta en local, ver [README](README.md) (backend FastAPI + frontend React)
**Video pitch:** [link]

---

## 1. ¿Qué modelo o arquitectura usaron?

**AndesUNet**, una red convolucional híbrida en dos etapas, definida una sola vez en `andescope/core.py`. Ese mismo
archivo lo usan el notebook de Kaggle y el producto.

1. **Codificador en la grilla GFS (17×13):** procesa una ventana temporal de horas consecutivas del GFS (RH, T, U, V
   normalizados, de t−2 a t+2) más la hora del día (seno/coseno).
2. **Remuestreo físico a 3 km:** con `grid_sample` y las coordenadas reales de ambas grillas (no con un upsampling
   ciego), así cada celda de 3 km lee los rasgos del lugar geográfico que le corresponde.
3. **U-Net sobre la grilla de 3 km (70×35):** combina esos rasgos con el relieve oficial (DEM, pendientes en x/y, módulo
   de la pendiente, relieve local respecto de 3×3 y 9×9 celdas, latitud y longitud) y un mapa estático aprendido.
4. **Salida:** la diferencia respecto de una base física: el GFS de esa hora interpolado a 3 km más la corrección
   media GFS→WRF por hora y píxel, aprendida en el train. Se re-escala a unidades físicas y se aplica un suavizado
   temporal de 3 horas.

**Pérdida:** MSE sobre la anomalía normalizada por variable, que equivale aproximadamente a optimizar cada término
RMSE/RMSE_clim de la métrica. **Validación:** corte temporal (entrena ≤ 15 jun 2024, valida 16–30 jun 2024), nunca
split aleatorio. Además se usó una validación "estacional" (entrena ≤ mayo, valida junio) para elegir la base. El
modelo final es un ensamble de 32 redes reentrenado con todo el train durante 20 épocas.

| | |
|---|---|
| Arquitectura | AndesUNet: codificador CNN en la grilla GFS + `grid_sample` geográfico + U-Net 70×35 con relieve; ensamble de 4 familias (estándar, grande, XL y XL2), 32 redes |
| Parámetros / tamaño de los pesos | 1.34 M (estándar), 2.44 M (grande), 5.24 M (XL) y 8.76 M (XL2) por red · ~470 MB en total en `models/` (solo pesos) |
| Score en el leaderboard público | **0.50590** (V14: ensamble V9 + Kernel Ridge/Ridge) · modelo de redes del producto: 0.49926 (v10); la evolución completa está en `reports/results.md` |
| Score en tu validación local | 0.3833 (v9, una red por familia, última época) frente a 0.3377 del starter oficial con la misma validación · v10: 0.3990 en la validación estacional (≤ mayo → junio) frente a 0.3898 de la v9 |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~1 s en una RTX 3060 Laptop (las 792 h del test en ~25 s con 32 redes) |

**Decisión clave:** el test (jul–ago) es de otra estación que el train (feb–jun). En lugar de predecir la anomalía
respecto de una climatología de otros meses, ANDESCOPE parte del **GFS del mismo instante interpolado a 3 km más una
corrección aprendida por hora y píxel**, y la red predice el resto. Eso subió el leaderboard de 0.472 a 0.493. Luego,
un suavizado temporal de 3 h y un ensamble de redes de distinto tamaño lo llevaron a 0.4978, y sumar dos familias más anchas (XL y XL2) a 0.4993.

## 2. ¿Para quién es y qué problema le resuelve?

**Usuario:** productores agrícolas de las zonas altoandinas del Callejón de Huaylas y la Cordillera Blanca (Áncash),
y las agencias agrarias y municipalidades que los acompañan. Cultivan papa, maíz, habas y pastos entre 2 500 y
4 000 m, donde una helada nocturna puede dañar la cosecha.

**Decisión:** hoy se basan en pronósticos regionales (una celda de ~27 km) que mezclan el valle con los nevados, o en la
experiencia. Así no saben **si su zona concreta** bajará de 0 °C esta madrugada. Con ANDESCOPE consultan su ubicación y
ven la temperatura mínima prevista en su celda de ~3 km, a qué hora ocurre y si cruza el umbral que ellos eligen. Con
eso deciden con anticipación si regar antes de la noche, cubrir almácigos o resguardar animales.

## 3. ¿Cuál es la propuesta de valor del producto?

Un pronóstico de temperatura **9 veces más fino por lado** (~3 km frente a ~27 km), **gratuito**, actualizado con el GFS
más reciente y que dice **dónde** se espera el frío y **cuándo**, con alertas configurables por umbral. El cómputo es
ligero: el pronóstico de 48 horas se genera en segundos en una laptop, frente a las horas de supercomputadora que
requiere una simulación WRF equivalente.

## 4. ¿Por qué tu producto es diferente a algo usual?

- Una app de clima común muestra un valor por ciudad o por celda de 10–30 km. ANDESCOPE **resuelve el relieve**:
  distingue la ladera expuesta del fondo del valle.
- La pantalla **GFS vs ANDESCOPE** muestra, lado a lado y con la misma escala, qué ve el pronóstico global y qué ve el
  modelo. Esto hace transparente el valor agregado.
- Las alertas no son una caja negra: el usuario elige el umbral (helada, helada fuerte, frío para ganado) y ve en el
  mapa el área afectada y la hora de la mínima en cada lugar.
- Es un producto honesto. Indica la procedencia de los datos y la hora del pronóstico, y no afirma daño agrícola: las
  alertas son orientativas.

## 5. ¿Cómo usa el producto la salida de tu modelo?

```
Open-Meteo GFS 0.25° (app/gfs_forecast.py, caché 3 h)
   → X (48 h, 17, 13, 4)
   → andescope.core.Predictor (models/andescope_ensemble.json): mismas ventanas, normalización y base del entrenamiento
                               (m_gfs_big/, m_gfs/, m_gfs_xl/, m_gfs_xl2/: andescope_norm.npz + pesos, 32 redes) + suavizado 3 h
   → Y (48 h, 70, 35, 4): RH, T, U, V a ~3 km
   → FastAPI: mapas por hora, series por punto, mínimas del periodo, alertas por umbral
   → React + Leaflet: panel, mapa, comparación, consulta localizada, alertas
```

El backend verifica la forma de salida (70×35×4) y la convierte a °C. También permite ejecutar el modelo sobre
**fechas pasadas** del GFS (archivo histórico de Open-Meteo) para revisar eventos de frío ya ocurridos.

## 6. Limitaciones y próximos pasos

- El modelo aprendió de simulaciones WRF (no de estaciones) de feb–jun 2024. El test y el uso actual caen en otras
  estaciones del año, así que puede haber sesgos estacionales (por ejemplo, la humedad en época seca).
- El viento (U, V) es la variable más difícil por su dependencia fina del relieve.
- El dominio se limita a la ventana WRF de la competencia (Cordillera Blanca).
- El GFS de Open-Meteo puede diferir ligeramente del GFS usado en la data oficial (mismo modelo, distinto
  procesamiento).
- Las alertas usan la temperatura del aire a 2 m. La helada radiativa en el cultivo puede ocurrir con el aire algo por
  encima de 0 °C, por eso el umbral es configurable.

**Próximos pasos:**
- validar contra estaciones del SENAMHI;
- calibrar umbrales con agrónomos por cultivo y fase;
- enviar alertas por WhatsApp/SMS en quechua y español;
- ampliar el dominio y entrenar con más meses.
