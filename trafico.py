import json
from ultralytics import YOLO, solutions
import cv2

# ============================================================
# --- CONFIGURACIÓN Y AJUSTES ---
# ============================================================
VIDEO_PATH = "D:/Trafico_video/trafico.mp4"  # ruta del video que se quiere analizar
OUTPUT_JSON = "D:/Trafico_video/resultados_trafico.json"


# ============================================================
# --- FUNCIÓN CLASIFICACIÓN LIGEROS/PESADOS ---
# ============================================================
def es_pesado(label: str) -> bool:
    pesados = ["truck", "bus"]
    return label in pesados


# ============================================================
# --- FUNCIÓN PRINCIPAL ---
# ============================================================
def main():
    # Cargar modelo YOLO
    model = YOLO("yolov8s.pt")
    names = model.model.names

    # ============================
    # SPEED ESTIMATOR (8.0.196)
    # ============================
    line_pts = [(0, 360), (1280, 360)]

    speed_obj = solutions.SpeedEstimator(
        region=line_pts,
        fps=fps,
        meter_per_pixel=0.05,
        max_hist=5,
        max_speed=120
    )
    speed_obj.CFG["verbose"] = False    

    # leer los frames por segundo del video
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    print(f"FPS detectados: {fps}")
    
    # Diccionario para guardar trayectorias por ID
    trayectorias = {}

    frame_idx = 0
    limite_frames = int(fps * 10)  # tiempo de video que se procesa

    # Usamos el modo track de Ultralytics (IDs persistentes) para no contar varias veces el mismo coche
    # Seguimiento con ByteTrack para mantener IDs persistentes
    for result in model.track(
        source=VIDEO_PATH, stream=True, persist=True, tracker="bytetrack.yaml", show=False
    ):
        # frame = result.plot() # dibuja las detecciones en el frame
        frame = result.orig_img
        result = speed_obj.estimate_speed(frame, result)
        if frame_idx >= limite_frames:
            break

        # si no hay IDs en ese frame, saltar
        if result.boxes.id is None:
            frame_idx += 1
            continue

        # Datos de detección
        ids = result.boxes.id.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        clases = result.boxes.cls.cpu().numpy()
        # ============================================================
        # --- FILTRAR TRAIN Y CAJAS GIGANTES ---
        # ============================================================
        ids_filtrados = []
        boxes_filtradas = []
        clases_filtradas = []

        FRAME_AREA = frame.shape[0] * frame.shape[1]

        for track_id, box, cls in zip(ids, boxes, clases):
            x1, y1, x2, y2 = box
            label = model.names[int(cls)]
            area = (x2 - x1) * (y2 - y1)

            # eliminar train SIEMPRE
            if label == "train":
                continue

            # eliminar cajas gigantes que no sean coche o camión
            if area > FRAME_AREA * 0.50 and label not in ["car", "truck"]:
                continue

            ids_filtrados.append(track_id)
            boxes_filtradas.append(box)
            clases_filtradas.append(cls)

        ids = ids_filtrados
        boxes = boxes_filtradas
        clases = clases_filtradas

        # ============================================================
        # --- FILTRO ESPACIAL: SOLO DETECTAR EN UNA FRANJA ---
        # ============================================================
        X_MIN, X_MAX = 200, 700
        Y_MIN, Y_MAX = 250, 340

        # Dibujra franja roja de conteo
        cv2.rectangle(frame, (X_MIN, Y_MIN), (X_MAX, Y_MAX), (0, 0, 255), 2)

        confidencias = result.boxes.conf.cpu().numpy()

        for track_id, box, cls, conf in zip(ids, boxes, clases, confidencias):

            # ignoramos detecciones de baja confianza
            if conf < 0.60:
                continue

            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            label = model.names[int(cls)]

            # si el centro NO está en la franja → ignorar
            if not (X_MIN <= cx <= X_MAX and Y_MIN <= cy <= Y_MAX):
                continue

            # Filtrar clases válidas
            if label not in ["car", "truck", "bus", "motorcycle"]:
                continue

            # ------GUARDAR TRAYECTORIAS-----
            track_id = int(track_id)
            if track_id not in trayectorias:
                trayectorias[track_id] = {"label": label, "frames": []}

            velocidad = speed_obj.speeds.get(track_id, 0)
            trayectorias[track_id]["frames"].append((frame_idx, cx, cy, velocidad))


        # Mostar ventana de video
        cv2.imshow("Detecciones", frame)
        if cv2.waitKey(1) == 27:
            break

        frame_idx += 1

    # ============================================================
    # --- CREAR JSON FINAL ---
    # ============================================================
    vehiculos = []
    # Convertirmos trayectorias en un listado limpio para el JSON
    for vid, data in trayectorias.items():

        # velocidad media del vehículo
        velocidades = [f[3] for f in data["frames"]]
        vel_media = sum(velocidades) / len(velocidades)

        vehiculos.append(
            {
                "id": vid,
                "tipo_yolo": data["label"],
                "categoria": "pesado" if es_pesado(data["label"]) else "ligero",
                "velocidad_kmh": round(vel_media, 2)
            }
        )


    total = len(vehiculos)
    ligeros = sum(1 for v in vehiculos if v["categoria"] == "ligero")
    pesados = sum(1 for v in vehiculos if v["categoria"] == "pesado")

    resumen = {
        "video": VIDEO_PATH,
        "fps": fps,
        "aforo total": total,
        "ligeros": ligeros,
        "pesados": pesados,
        "vehiculos": vehiculos,
    }
    # Guardar JSON con indentación correcta
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    print(f"Análisis completado. Resultados guardados en {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
