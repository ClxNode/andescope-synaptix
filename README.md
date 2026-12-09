# ANDESCOPE · SYNAPTIX

**Inteligencia meteorológica de alta resolución para proteger las decisiones en los Andes.**

Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP) · equipo **SYNAPTIX** · competencia Kaggle `hackathon-ia-pucp-2026`

ANDESCOPE toma el pronóstico global **GFS (~27 km, grilla 17×13)** y lo convierte, con una red neuronal entrenada
sobre simulaciones **WRF de 3 km**, en mapas de **70×35 celdas (~3 km)** de temperatura, humedad y viento para la
Cordillera Blanca y el Callejón de Huaylas (Áncash). Con esos mapas, un agricultor altoandino puede ver **qué zonas
concretas** bajarán de un umbral de frío en las próximas 48 horas, algo que el GFS no distingue porque promedia en una
sola celda un valle a 2 500 m y un nevado de 6 000 m.

> El modelo del producto es **exactamente el mismo** que generó nuestra submission final de Kaggle (LB público **0.49926**, submission 10): el ensamble definido en `models/andescope_ensemble.json` (`models/m_gfs_big/` + `models/m_gfs/` + `models/m_gfs_xl/` + `models/m_gfs_xl2/`, 32 redes).

- **Video pitch:** [https://www.youtube.com/watch?v=nwKgjLTQKz4]
- **Integrantes:** Juan Vidal Berrocal Ccapcha, Cesar Rodrigo Milla Gomez, Kevin Esty Carvallo Neciosup, Mathias Dylan Henry Quispe Charres
- **Mejor score Kaggle (LB público): 0.50590** (V14, ensamble de Mathias Quispe: 70 % V9 + 30 % Kernel Ridge / Ridge) · ver [Submissions V13 y V14](#submissions-v13-y-v14-ensambles-con-kernel-ridge)
- **Reporte del producto:** [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) · **Resultados del modelo:** [`reports/results.md`](reports/results.md)

---

## Resultados del modelo

| Modelo | Validación local | Leaderboard público |
|---|---|---|
| Climatología horaria | 0.0000 | 0.0 (por definición) |
| Starter oficial (CNN chica) | 0.3377 | ≈0.40 (referencia del kickoff) |
| ANDESCOPE v1 · base climatología | 0.3487 | 0.47229 |
| ANDESCOPE v3 · base GFS + relieve + suavizado temporal | 0.3607 | 0.49261 |
| ANDESCOPE v8 · ensamble GFS grande + estándar | — | 0.49655 |
| ANDESCOPE v9 (notebook) · 10 redes grandes + 10 estándar | 0.3833 | 0.49777 |
| ANDESCOPE v10 (modelo del producto) · v9 + 6 redes XL + 6 redes XL2 | 0.3990 (val. estacional) | 0.49926 |
| V13 · 85 % V9 + 15 % Kernel Ridge (Mathias Quispe) | — | 0.50316 |
| **V14 · 70 % V9 + 30 % (Kernel Ridge + Ridge en T y U) (Mathias Quispe)** | — | **0.50590** |

Historial completo, aprendizajes y experimentos: [`reports/results.md`](reports/results.md).

Métrica oficial: `score = 1 − mean_v(RMSE_v / RMSE_climatología_v)` sobre RH, T, U, V. **Mayor es mejor.**
Validación local: corte temporal (entrena hasta el 15 jun 2024, valida 16–30 jun 2024), nunca split aleatorio.

---

## Estructura

```text
├── andescope/                    ← núcleo compartido (UNA sola implementación)
│   ├── core.py                   ← ventanas, normalización, relieve, AndesUNet, Predictor
│   └── training.py               ← bucle de entrenamiento
├── train/
│   ├── submission_notebook.ipynb ← notebook reproducible: data oficial → modelo → submission.csv + pesos
│   ├── experiments.py            ← experimentos de validación (registro en reports/experiments.csv)
│   ├── tune_postprocess.py       ← ajuste del suavizado temporal en validación
│   ├── make_submission.py        ← submission.csv desde models/ con el Predictor del producto
│   ├── ANDESCOPE_V13.ipynb       ← ensamble V13 (V9 + Kernel Ridge) · LB 0.50316
│   ├── ANDESCOPE_V14.ipynb       ← ensamble V14 (V9 + Kernel Ridge + Ridge) · LB 0.50590
│   ├── train_family.py           ← entrena una familia extra sobre todo el train (XL, XL2 de la v10)
│   ├── push50_val.py             ← validación estacional (≤ mayo → junio) de familias y ensambles
│   └── starter_notebook.ipynb    ← starter oficial (baseline, sin cambios)
├── models/
│   ├── andescope_ensemble.json   ← qué familias se promedian y el suavizado temporal
│   ├── m_gfs_big/                ← AndesUNet grande · base GFS (andescope.pt, _norm.npz, _config.json)
│   ├── m_gfs/                    ← AndesUNet estándar · base GFS
│   ├── m_gfs_xl/                 ← AndesUNet XL (enc 128 / base 96) · pesos partidos en andescope_part*.pt
│   └── m_gfs_xl2/                ← AndesUNet XL2 (enc 128 / base 128) · pesos partidos en andescope_part*.pt
├── app/
│   ├── gfs_forecast.py           ← GFS actual de Open-Meteo en el formato de la competencia (oficial)
│   ├── ejemplo_producto.py       ← ejemplo oficial, ahora con nuestro modelo
│   ├── backend/                  ← API FastAPI (main.py, services.py)
│   └── frontend/                 ← React + TypeScript + Tailwind + Leaflet
├── reports/                      ← experiments.csv, results.md, results.json
└── data/                         ← data de Kaggle (no se sube a GitHub)
```

Entrenamiento, notebook, API y ejemplo importan **el mismo** `andescope/core.py`: la normalización, las ventanas
temporales y la arquitectura no se duplican entre entrenamiento e inferencia.

## Instalar y abrir la página web en local (paso a paso)

Requisitos: **Python 3.10+**, **Node.js 18+** y **Git**. No necesita GPU ni claves de API (el GFS se baja gratis de Open-Meteo, hace falta internet).

1. **Clonar el repositorio**
   ```bash
   git clone https://github.com/ClxNode/andescope-synaptix.git
   cd andescope-synaptix
   ```
2. **Crear el entorno de Python e instalar dependencias**
   ```bash
   python -m venv .venv
   # Windows:  .venv\Scripts\activate      Linux/Mac:  source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Poner la data estática de Kaggle** (la app solo necesita `data/static.npz`: relieve y coordenadas)
   ```bash
   kaggle competitions download -c hackathon-ia-pucp-2026
   # descomprimir hackathon-ia-pucp-2026.zip dentro de data/  →  data/static.npz
   ```
4. **Compilar la página (frontend)**
   ```bash
   cd app/frontend
   npm install
   npm run build
   cd ../..
   ```
5. **Levantar el servidor** (desde la raíz del repositorio)
   ```bash
   uvicorn app.backend.main:app --port 8000
   ```
6. **Abrir la página:** <http://localhost:8000> · documentación de la API: <http://localhost:8000/docs>

Modo desarrollo (opcional): con el backend corriendo (paso 5), en otra terminal `cd app/frontend && npm run dev` y abrir
<http://localhost:5173>.

Problemas comunes: si la página dice que falta `data/static.npz`, revisar el paso 3; si el puerto 8000 está ocupado,
usar `--port 8001`; la primera carga tarda unos segundos porque descarga el GFS y carga las 32 redes (en CPU también funciona).

---

## Instalación

Requisitos: Python 3.10+ (probado con 3.13), Node 18+ (probado con 24). GPU opcional (probado en RTX 3060 6 GB; en CPU también corre).

```bash
git clone https://github.com/ClxNode/andescope-synaptix.git
cd andescope-synaptix
python -m venv .venv
# Windows: .venv\Scripts\activate   ·   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
# GPU NVIDIA (opcional): pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### Data

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/      # train.npz, test.npz, static.npz, sample_submission.csv
```

| Archivo | Contenido |
|---|---|
| `train.npz` | `X` (2935, 17, 13, 4) GFS · `Y` (2935, 70, 35, 4) WRF · `times` (18 feb – 30 jun 2024, UTC) |
| `test.npz` | `X` (792, 17, 13, 4) · `times` (2 jul – 4 ago 2024) |
| `static.npz` | `dem` (70, 35) en m (115–5 782 m), coordenadas de ambas grillas |

Variables: `RH` (%), `T` (K), `U`, `V` (m/s). GFS: fila 0 = norte. WRF/DEM: fila 0 = sur.

---

## 1 · Entrenar y generar la submission

```bash
jupyter nbconvert --to notebook --execute --inplace train/submission_notebook.ipynb
```

El notebook (semillas fijas, rutas relativas, salidas guardadas) valida con el corte temporal, reentrena las familias
del ensamble sobre todo el train, guarda los pesos en `models/` y genera `train/submission.csv` **con el mismo
`Predictor` que usa el producto**. También corre en Kaggle/Colab (la primera celda clona el repositorio si hace falta).
Tiempo aproximado: ~50 min en una RTX 3060 Laptop (20 redes). Con `QUICK=1` corre una versión corta para probar el flujo.

El notebook entrena las dos familias de la v9 (grande y estándar). La v10 suma dos familias más anchas, entrenadas
igual (toda la data, 20 épocas, última época) con:

```bash
python train/train_family.py --name m_gfs_xl  --enc_w 128 --base 96  --seeds 0 1 2 3 4 5
python train/train_family.py --name m_gfs_xl2 --enc_w 128 --base 128 --seeds 0 1 2 3 4 5
```

(~50 min en una RTX 3060 Laptop). Los pesos de más de 90 MB se parten en `andescope_part*.pt` para respetar el
límite de 100 MB de GitHub; el `Predictor` los vuelve a unir.

Para regenerar la submission desde los pesos ya entrenados (sin reentrenar):

```bash
python train/make_submission.py --out submission.csv
```

Experimentos individuales:

```bash
python train/experiments.py --name unet_l5 --lags -2 -1 0 1 2
```

### Submissions V13 y V14 (ensambles con Kernel Ridge)

Notebooks de Mathias Quispe: `train/ANDESCOPE_V13.ipynb` (LB **0.50316**) y `train/ANDESCOPE_V14.ipynb` (LB **0.50590**).
Entrenan en CPU (~30 s) un modelo Kernel Ridge (PCA 80 sobre ventanas GFS t−3/t/t+3, residuo respecto del GFS
interpolado) y, en la V14, un Ridge lineal para T y U, y los mezclan con el CSV de la V9. Solo usan la data oficial.

1. Generar la V9 con `train/submission_notebook.ipynb` y renombrar `train/submission.csv` a
   `submission_9_notebook_gfs_big10_std10.csv` en la carpeta desde donde se corre el notebook.
2. Poner `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `hackdata/` (o fijar `DATA_DIR` en la primera celda).
3. Ejecutar el notebook: escribe `submission_v13_blend.csv` / `submission_v14.csv`.

Verificado en local: la V13 regenerada coincide con el CSV enviado (diferencia máxima 2·10⁻⁵, redondeo del 5.º decimal).
El aplicativo usa el ensamble de redes v10 (0.49926); los componentes Kernel Ridge/Ridge no están integrados en la app.

## 2 · Inferencia (mismo modelo, desde Python)

```python
import numpy as np
from andescope.core import Predictor
from app.gfs_forecast import get_gfs_forecast

static = dict(np.load("data/static.npz"))
pred = Predictor("models", static)                 # carga pesos + normalización del entrenamiento
X, times = get_gfs_forecast(forecast_hours=48)    # (H, 17, 13, 4)
Y = pred.predict(X, times)                        # (H, 70, 35, 4): RH %, T K, U, V m/s · fila 0 = sur
```

```bash
python app/ejemplo_producto.py                    # ejemplo oficial con nuestro modelo → app/salidas/alerta_heladas.png
```

## 3 · Backend (FastAPI)

```bash
uvicorn app.backend.main:app --port 8000          # desde la raíz del repositorio
```

Swagger: <http://localhost:8000/docs>

| Endpoint | Descripción |
|---|---|
| `GET /api/health` | Estado del sistema y del modelo |
| `GET /api/forecast` | Pronóstico GFS actual procesado por el modelo + resumen horario, grillas y procedencia |
| `GET /api/forecast/field` | Mapa de una variable/hora: `source=model` (70×35) o `source=gfs` (17×13) |
| `POST /api/predict` | Ejecuta el modelo sobre el GFS actual o sobre una fecha pasada (`mode=historico`) |
| `GET /api/locations` | Lugares de referencia del dominio con su altitud |
| `GET /api/point` | Serie horaria del modelo y del GFS en una coordenada |
| `GET /api/alerts` | Alertas orientativas con umbral configurable |
| `GET /api/metrics` | Métricas de validación, experimentos y configuración del modelo |

El GFS se descarga de Open-Meteo con `app/gfs_forecast.py` y se guarda en caché 3 horas (`app/gfs_cache.npz`) para
respetar los límites del plan gratuito.

## 4 · Frontend (React)

```bash
cd app/frontend
npm install
npm run dev            # http://localhost:5173 (redirige /api al backend en :8000)
```

O, para servir todo desde el backend: `npm run build` y abrir <http://localhost:8000>.

Pantallas: **Panel** · **Mapa inteligente** · **GFS vs ANDESCOPE** · **Consulta localizada** · **Alertas agrícolas** · **Modelo y métricas**.

---

## Reglas de datos respetadas

- El modelo se entrenó **solo** con la data oficial de la competencia. `gfs_forecast.py` se usa únicamente en el producto.
- La data de Kaggle no se sube al repositorio. No hay claves de API en el código.
- Las alertas son **orientativas**: umbrales configurables sobre la temperatura del aire a 2 m, sin validación agronómica.

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution
climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial
Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

Plantilla oficial: https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026
