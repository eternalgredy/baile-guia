# Guía de Baile con IA

Herramienta que analiza videos de baile y genera guías visuales mediante **rotoscopía**: usa [MediaPipe Pose](https://github.com/google-ai-edge/mediapipe) para detectar 33 puntos 3D del cuerpo en tiempo real y superpone el esqueleto animado y/o la silueta del bailarín sobre el video.

---

## Características

- Detección de 33 puntos clave del cuerpo en 3D (MediaPipe Pose)
- Overlay de esqueleto animado con colores personalizables
- Máscara de silueta del bailarín (segmentación de persona)
- 3 estilos visuales: completo, solo esqueleto, solo silueta
- 3 modos de fondo: original, negro, difuminado
- Funciona en CPU, sin necesidad de GPU
- Barra de progreso en tiempo real
- CLI sencilla con argparse

---

## Instalación

### Requisitos
- Python 3.9 o superior
- Windows / Linux / macOS

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/juanraro321/baile-guia.git
cd baile-guia

# 2. Crear entorno virtual
python -m venv venv

# 3. Activar entorno virtual
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# 4. Instalar dependencias
pip install -r requirements.txt
```

---

## Uso

```bash
python main.py -i tu_video.mp4 -o output/guia.mp4
```

### Opciones

| Opción | Valores | Descripción |
|--------|---------|-------------|
| `-i / --input` | ruta | Video de baile de entrada (requerido) |
| `-o / --output` | ruta | Video guía de salida (default: `output/guia.mp4`) |
| `--style` | `full` \| `skeleton_only` \| `silhouette_only` | Estilo visual (default: `full`) |
| `--background` | `original` \| `black` \| `blur` | Tipo de fondo (default: `original`) |
| `--complexity` | `0` \| `1` \| `2` | Velocidad vs precisión del modelo (default: `1`) |
| `--no-counter` | — | Ocultar el contador de frames / tiempo |
| `--debug` | — | Mostrar índices numéricos de landmarks |

### Ejemplos

```bash
# Guía con esqueleto y silueta, fondo negro (estilo rotoscopía clásica)
python main.py -i assets/salsa.mp4 -o output/salsa_guia.mp4 --style full --background black

# Solo esqueleto, máxima precisión
python main.py -i assets/tango.mp4 --style skeleton_only --complexity 2

# Solo silueta, fondo difuminado
python main.py -i assets/hip_hop.mp4 --style silhouette_only --background blur

# Modo debug: ver índices de landmarks
python main.py -i assets/baile.mp4 --debug
```

---

## Estructura del Proyecto

```
baile-guia/
├── src/
│   ├── pose_extractor.py   # Extrae keypoints con MediaPipe Pose
│   ├── rotoscopy.py        # Dibuja esqueleto + silueta sobre frames
│   └── guide_generator.py  # Pipeline completo: video → video guía
├── assets/                 # Coloca aquí tus videos de entrada
├── output/                 # Los videos guía se guardan aquí
├── tests/                  # Tests unitarios
├── main.py                 # Punto de entrada CLI
├── requirements.txt
└── README.md
```

---

## Cómo Funciona

```
video.mp4
   → frame a frame (OpenCV)
   → BGR → RGB
   → MediaPipe Pose.process()
   → 33 landmarks + máscara de segmentación
   → preparar fondo (original / negro / blur)
   → dibujar silueta (alpha-blend)
   → dibujar esqueleto (líneas + círculos)
   → HUD contador de frames
   → VideoWriter → output_guia.mp4
```

MediaPipe detecta 33 puntos del cuerpo:

| Zona | Puntos clave |
|------|-------------|
| Cara | Nariz, ojos, orejas (0–10) |
| Torso | Hombros (11–12), caderas (23–24) |
| Brazos | Codos (13–14), muñecas (15–16) |
| Piernas | Rodillas (25–26), tobillos (27–28), pies (29–32) |

---

## Tests

```bash
pip install pytest
pytest tests/
```

---

## Tecnologías

- [MediaPipe Pose](https://github.com/google-ai-edge/mediapipe) — detección de pose en tiempo real
- [OpenCV](https://opencv.org/) — procesamiento de video
- [NumPy](https://numpy.org/) — operaciones matriciales
- [tqdm](https://github.com/tqdm/tqdm) — barra de progreso

---

## Licencia

MIT — ver [LICENSE](LICENSE)
