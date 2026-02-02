from ultralytics import solutions
import cv2
import numpy as np

def calibrar_meter_per_pixel(video_path, metros_reales=10.0):
    """Calibración rápida: 2 clics para obtener meter_per_pixel"""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
   
    puntos = []
   
    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(puntos) < 2:
            puntos.append((x, y))
            cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
            if len(puntos) == 2:
                cv2.line(frame, puntos[0], puntos[1], (255, 0, 0), 2)
                cv2.putText(frame, f"{metros_reales}m", ((puntos[0][0]+puntos[1][0])//2, (puntos[0][1]+puntos[1][1])//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
            cv2.imshow("CALIBRAR: 2 clics (distancia real = {}m)".format(metros_reales), frame)
   
    cv2.namedWindow("CALIBRAR: 2 clics (distancia real = {}m)".format(metros_reales))
    cv2.setMouseCallback("CALIBRAR: 2 clics (distancia real = {}m)".format(metros_reales), click_event)
    cv2.imshow("CALIBRAR: 2 clics (distancia real = {}m)".format(metros_reales), frame)
   
    print("HAZ 2 CLICS en puntos que sepas que están a {} metros (ej: marcas de carril)".format(metros_reales))
    while len(puntos) < 2:
        cv2.waitKey(1)
    cv2.destroyAllWindows()

   
    if len(puntos) != 2:
        raise ValueError("¡SELECCIONA 2 PUNTOS!")
   
    dist_pix = np.hypot(puntos[1][0]-puntos[0][0], puntos[1][1]-puntos[0][1])
    meter_per_pixel = metros_reales / dist_pix
    print(f"✅ meter_per_pixel = {meter_per_pixel:.6f}")
    return meter_per_pixel

# === CONFIGURACIÓN ===
video_path = "videos\GOPR0050.MP4"
output_path = "speed_line_output.mp4"

# TU LÍNEA ESPECÍFICA (ajusta según tu vídeo)
LINE_Y = None  # se calculará automáticamente o cámbialo manual: 300, 400, etc.

# Solo estos vehículos (IDs de COCO: car=2, truck=5, bus=7, motorcycle=16)
VEHICLES = [2, 5, 7, 16]

# === 1. CALIBRAR ===
print("🔧 CALIBRANDO...")
METER_PER_PIXEL = calibrar_meter_per_pixel(video_path, metros_reales=5.0)  # ajusta metros_reales

# === 2. PROCESAR VÍDEO ===
cap = cv2.VideoCapture(video_path)
assert cap.isOpened(), "Error al abrir el video"

w, h, fps = (
    int(cap.get(x))
    for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS)
)

video_writer = cv2.VideoWriter(
    output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
)

# SpeedEstimator CON TUS CLASES FILTRADAS
speedestimator = solutions.SpeedEstimator(
    model="yolov8m.pt",  # o "yolov8m.pt"
    show=False,          # sin ventana para ir rápido
    fps=fps,
    meter_per_pixel=METER_PER_PIXEL,
    classes=VEHICLES,    # ¡SOLO TUS VEHÍCULOS!
    max_hist=10          # más frames para mejor estimación
)

# Línea amarilla donde SOLO medimos velocidad
LINE_Y = h // 2 if LINE_Y is None else LINE_Y  # centro por defecto

print(f"📏 Línea de medición en Y={LINE_Y}")
print("🚗 Procesando...")

frame_count = 0
while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        break
   
    frame_count += 1
   
    # SpeedEstimator procesa
    results = speedestimator(im0)
    annotated = results.plot_im.copy()
    # TU LÍNEA ESPECÍFICA (amarilla, gruesa)
    cv2.line(annotated, (0, LINE_Y), (w, LINE_Y), (0, 255, 255), 4)
    
    for track in results.output:
        x1, y1, x2, y2 = track["box"]
        center_y = (y1 + y2) // 2
    
        # Verifica si el centro cruza la línea de medición
        if abs(center_y - LINE_Y) < 10:  # margen de 10 píxeles
            if track.speed_kmh > 5:  # filtra velocidades absurdas
                cv2.putText(
                    annotated,
                    f"{track.speed_kmh:.1f} km/h",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
    video_writer.write(annotated)
    if frame_count % 100 == 0:
        print(f"Procesados {frame_count} frames...")

cap.release()
video_writer.release()
cv2.destroyAllWindows()

print(f"✅ Listo! Mira '{output_path}' con VLC")