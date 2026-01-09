# Detector de Impactos en Video con Clips y Capturas

Este script analiza videos de cámaras de seguridad y detecta cambios visuales sutiles (como hojas cayendo sobre un carro). Para cada evento detectado, guarda:

- Una imagen del momento exacto.
- Un clip de video de 8 segundos (3s antes + 5s después) para ver el contexto.

## Características
- Detecta cambios sutiles usando contraste y desenfoque.
- Guarda clips y capturas automáticamente.
- Muestra progreso en tiempo real.

## Requisitos
- Python 3
- OpenCV (`pip install opencv-python`)
- NumPy (`pip install numpy`)

## Uso
```bash
python detectar_impacto_con_clip.py ruta/al/video.mp4
