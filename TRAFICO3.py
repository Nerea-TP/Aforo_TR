import cv2
import pandas as pd
import json
from ultralytics import YOLO
import math

# =====================
# CONFIGURACIÓN
# =====================
VIDEO_PATH = "trafico.mp4"
OUTPUT_JSON = "report.json"
MAX_SECONDS = 20
# PIXEL_TO_KMH = 0.5 # factor empírico (ajustable)
meter_per_pixel = 16.5/338.74  #(longitu real / longitud_pixel)
# =====================
# MODELO YOLO
# =====================
model = YOLO("yolov8n.pt")

# =====================
# VIDEO
# =====================
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)   
max_frames = int(MAX_SECONDS * fps)
PIXEL_TO_KMH = meter_per_pixel *fps * 3.6  

# =====================
# ESTRUCTURAS
# =====================
vehicle_data = []
vehicle_positions = {} # id -> (cx, cy, frame)

frame_count = 0

# =====================
# PROCESAMIENTO
# =====================
for result in model.track(
    source=VIDEO_PATH,
    stream=True,
    persist=True,
    imgsz=640,
    conf=0.5,
    classes=[2, 3, 5, 7],
    tracker="bytetrack.yaml"
):
    if frame_count >= max_frames:
        break

    if result.boxes.id is None:
        frame_count += 1
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for box, vid, cls in zip(boxes, ids, classes):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        speed_kmh = None

        if vid in vehicle_positions:
            prev_cx, prev_cy, prev_frame = vehicle_positions[vid]
            dx = cx - prev_cx
            dy = cy - prev_cy
            dist = math.sqrt(dx**2 + dy**2)
            dt = (frame_count - prev_frame) / fps

            if dt > 0:
                speed_kmh = (dist / dt) * PIXEL_TO_KMH

        vehicle_positions[vid] = (cx, cy, frame_count)

        vehicle_data.append({
            "frame": frame_count,
            "vehicle_id": int(vid),
            "type": int(cls),
            "speed_kmh": speed_kmh
        })

    frame_count += 1

cap.release()

# =====================
# POSTPROCESADO
# =====================
df = pd.DataFrame(vehicle_data)

class_map = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

df["vehicle_type"] = df["type"].map(class_map)
df["category"] = df["vehicle_type"].apply(
    lambda x: "pesado" if x in ["bus", "truck"] else "ligero"
)

# eliminar velocidades nulas
df = df.dropna(subset=["speed_kmh"])

summary = (
    df.groupby(["vehicle_id", "vehicle_type", "category"])
      .agg(
          average_speed_kmh=("speed_kmh", "mean"),
          max_speed_kmh=("speed_kmh", "max"),
          frames_detected=("frame", "count")
      )
      .reset_index()
)

# =====================
# JSON FINAL
# =====================
output = {
    "video_info": {
        "duration_analyzed_seconds": MAX_SECONDS,
        "fps": fps,
        "total_vehicles_detected": int(summary["vehicle_id"].nunique())
    },
    "vehicles": summary.to_dict(orient="records")
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)

print("✔ Procesamiento completado")
print(f"✔ Vehículos únicos: {output['video_info']['total_vehicles_detected']}")
print(f"✔ JSON generado: {OUTPUT_JSON}")