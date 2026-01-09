import cv2
import numpy as np
import os
import sys
import time

def detect_impact_with_clip(video_path, threshold=2000, min_area=50, resize_factor=0.5, output_folder="~/Downloads"):
    """
    Detecta cambios visuales sutiles y guarda:
    - Una imagen del evento.
    - Un clip de video de 8 segundos (3s antes + 5s después).
    """
    # Expandir ~ a ruta completa
    output_folder = os.path.expanduser(output_folder)
    os.makedirs(output_folder, exist_ok=True)

    if not os.path.exists(video_path):
        print(f"❌ Error: El archivo '{video_path}' no existe.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: No se pudo abrir el video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0

    ret, prev_frame = cap.read()
    if not ret:
        print("❌ Error: No se pudo leer el primer fotograma.")
        cap.release()
        return

    # Reducir resolución y preparar frame anterior
    prev_frame = cv2.resize(prev_frame, (0, 0), fx=resize_factor, fy=resize_factor)
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.equalizeHist(prev_gray)
    prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)

    print(f"🔍 Analizando video de {total_frames} frames ({total_frames / fps:.1f} segundos)...")
    events = []
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (0, 0), fx=resize_factor, fy=resize_factor)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Calcular diferencia absoluta entre fotogramas
        diff = cv2.absdiff(prev_gray, gray)
        
        # Umbralizar para resaltar cambios fuertes
        _, thresh = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
        
        # Eliminar ruido pequeño
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        # Calcular área total de cambio
        change_area = cv2.countNonZero(thresh)

        if change_area > threshold:
            # Verificar que haya al menos una región conectada grande
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            large_change = any(cv2.contourArea(c) >= min_area for c in contours)
            
            if large_change:
                timestamp_sec = frame_count / fps
                minutes = int(timestamp_sec // 60)
                seconds = int(timestamp_sec % 60)
                ms = int((timestamp_sec - int(timestamp_sec)) * 1000)
                print(f"⚠️  Evento detectado en {minutes:02d}:{seconds:02d}.{ms:03d} (frame {frame_count})")
                events.append((timestamp_sec, frame_count))

                # Guardar imagen del evento
                img_filename = f"{output_folder}/evento_{len(events):03d}_{minutes:02d}m{seconds:02d}s.jpg"
                cv2.imwrite(img_filename, frame)
                print(f"   ➤ Imagen guardada: {img_filename}")

                # Guardar clip de video (8 segundos: 3s antes + 5s después)
                clip_start_frame = max(0, frame_count - int(3 * fps))  # 3 segundos antes
                clip_end_frame = min(total_frames - 1, frame_count + int(5 * fps))  # 5 segundos después
                clip_duration_frames = clip_end_frame - clip_start_frame + 1

                # Crear un nuevo videoWriter para el clip
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec compatible
                clip_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * resize_factor)
                clip_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * resize_factor)
                clip_filename = f"{output_folder}/clip_evento_{len(events):03d}_{minutes:02d}m{seconds:02d}s.mp4"
                
                out = cv2.VideoWriter(clip_filename, fourcc, fps, (clip_width, clip_height))

                # Volver al frame inicial del clip
                cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start_frame)

                # Leer y guardar los frames del clip
                for i in range(clip_duration_frames):
                    ret_clip, frame_clip = cap.read()
                    if ret_clip:
                        frame_clip = cv2.resize(frame_clip, (clip_width, clip_height))
                        out.write(frame_clip)
                    else:
                        break

                out.release()
                print(f"   ➤ Clip guardado: {clip_filename}")

        # Mostrar progreso cada 100 frames
        if frame_count % 100 == 0:
            elapsed_time = time.time() - start_time
            percent_done = (frame_count / total_frames) * 100
            remaining_frames = total_frames - frame_count
            estimated_remaining = (elapsed_time / frame_count) * remaining_frames if frame_count > 0 else 0
            print(f"⏳ Progreso: {percent_done:5.1f}% | Frames: {frame_count}/{total_frames} | Tiempo transcurrido: {int(elapsed_time)}s | Estimado restante: {int(estimated_remaining)}s")

        prev_gray = gray.copy()
        frame_count += 1

    cap.release()
    elapsed_total = time.time() - start_time
    print(f"\n✅ Análisis completado en {int(elapsed_total)} segundos. Se encontraron {len(events)} posibles eventos.")
    if events:
        print("\n📌 Lista de marcas de tiempo (en segundos):")
        for t, _ in events:
            m = int(t // 60)
            s = int(t % 60)
            ms = int((t - int(t)) * 1000)
            print(f"  → {m:02d}:{s:02d}.{ms:03d}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python detectar_impacto_con_clip.py <ruta_al_video>")
        print("Ejemplo: python detectar_impacto_con_clip.py /home/javi/Desktop/video/CAM.21_NVR_TELAP_20260106054242_20260106074638_1049247.mp4")
        sys.exit(1)

    video_file = sys.argv[1]

    detect_impact_with_clip(
        video_path=video_file,
        threshold=2000,      # más bajo para detectar cambios sutiles
        min_area=50,         # más bajo para regiones pequeñas
        resize_factor=0.5,   # reduce resolución para velocidad
        output_folder="~/Downloads"
    )