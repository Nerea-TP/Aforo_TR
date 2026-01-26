from ultralytics import YOLO
from ultralytics.solutions import speed_estimation
import cv2

model = YOLO("yolov8m.pt")
names = model.model.names

cap = cv2.VideoCapture("trafico.mp4")
assert cap.isOpened(), "Error al abrir el video"
w, h, fps = (
    int(cap.get(x))
    for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS)
)

# video writer
video_writer = cv2.VideoWriter(
    "speed_estimation_output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
)
line_pts = [(0, h / 2), (w, h / 2)]  # Línea horizontal en el centro del frame

# iniicarzación del estimador de velocidad
speed_obj = speed_estimation.SpeedEstimator(
    region=line_pts,  # Updated from reg_pts
    show=True,        # Updated from view_img
    classes=names  # Model file specified directly
)  
while cap.isOpened():
   
    success, im0 = cap.read()
    if not success:
         break
    tracks = model.track(im0, persist=True, show=False)
    
    # im0 = speed_obj.estimate_speed(im0, tracks)
    im0 = speed_obj.process(tracks)
    video_writer.write(im0)
cap.release()
video_writer.release()
cv2.destroyAllWindows()