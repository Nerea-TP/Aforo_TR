import cv2
import json
from ultralytics import YOLO, solutions

# =========================
# CONFIGURACIÓN
# =========================
VIDEO_PATH = "trafico.mp4"
OUTPUT_JSON = "resultado_trafico.json"
PROCESS_SECONDS = 20

VEHICLE_CLASSES = {
    "car": "ligero",
    "motorcycle": "ligero",
    "bus": "pesado",
    "truck": "pesado"
}

CLASSES_TO_USE = [2, 3, 5, 7]  # car, motorcycle, bus, truck
METER_PER_PIXEL = 0.06          # ajustar según cámara
MAX_SPEED = 200                 # km/h máximo

# =========================
# INICIALIZAR MODELOS
# =========================
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
max_frames = int(fps * PROCESS_SECONDS)

speed_estimator = solutions.SpeedEstimator(
    fps=fps,
    meter_per_pixel=METER_PER_PIXEL,
    max_speed=MAX_SPEED,
)

vehicles_data = {}
frame_count = 0

# =========================
# PROCESAMIENTO
# =========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame_count > max_frames:
        break

    # 1️⃣ Detección + tracking con YOLOv8
    results = model.track(
        frame,
        tracker="bytetrack.yaml",
        persist=True,
        conf=0.25,
        classes=CLASSES_TO_USE
    )

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy()
        classes_detected = results[0].boxes.cls.cpu().numpy()

        # Filtrar solo clases deseadas
        filtered_boxes = []
        filtered_ids = []
        filtered_classes = []
        for box, tid, cls in zip(boxes, track_ids, classes_detected):
            class_name = model.names[int(cls)]
            if class_name in VEHICLE_CLASSES:
                filtered_boxes.append(box)
                filtered_ids.append(int(tid))
                filtered_classes.append(class_name)

        # 2️⃣ Calcular velocidad usando SpeedEstimator
        speed_estimator.process(frame, boxes=filtered_boxes, ids=filtered_ids)

        # 3️⃣ Guardar velocidad por track_id
        for tid, cls_name in zip(filtered_ids, filtered_classes):
            speed = speed_estimator.spd.get(tid, 0)
            if tid not in vehicles_data:
                vehicles_data[tid] = {
                    "id": tid,
                    "tipo": VEHICLE_CLASSES[cls_name],
                    "clase": cls_name,
                    "velocidades_km_h": []
                }
            if speed is not None:
                vehicles_data[tid]["velocidades_km_h"].append(round(speed, 2))

    frame_count += 1

cap.release()

# =========================
# GENERAR JSON FINAL
# =========================
resultado = {
    "duracion_video_segundos": PROCESS_SECONDS,
    "vehiculos_totales": len(vehicles_data),
    "vehiculos": []
}

for v in vehicles_data.values():
    avg_speed = (
        sum(v["velocidades_km_h"]) / len(v["velocidades_km_h"])
        if v["velocidades_km_h"] else None
    )
    resultado["vehiculos"].append({
        "id": v["id"],
        "tipo": v["tipo"],
        "clase": v["clase"],
        "velocidad_media_km_h": round(avg_speed, 2) if avg_speed else None
    })

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(resultado, f, indent=4, ensure_ascii=False)

print("✅ Procesamiento terminado")
print(f"Vehículos detectados: {len(vehicles_data)}")
print(f"Resultado guardado en {OUTPUT_JSON}")