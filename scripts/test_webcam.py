import cv2
from pathlib import Path
from ultralytics import YOLO

# MODEL_PATH = Path(r"D:\fire-detection-yolo\runs\detect\runs\fire_smoke_yolo11s_512_aug\weights\best.pt")
# MODEL_PATH = Path(r"D:\fire-detection-yolo\runs\detect\runs\fire_smoke_yolo_gpu_b16\weights\best.pt")
MODEL_PATH = Path(r"D:\fire-detection-yolo\models\best_nano_111.pt")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Không tìm thấy model: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Không mở được webcam. Thử đổi cv2.VideoCapture(0) thành cv2.VideoCapture(1).")

CONF_THRES = 0.28

print("Đang test webcam. Nhấn ESC để thoát.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Không đọc được webcam.")
        break

    results = model.predict(
        frame,
        conf=CONF_THRES,
        imgsz=416,
        device=0,
        verbose=False
    )

    fire_detected = False
    smoke_detected = False
    annotated_frame = frame.copy()

    for result in results:
        annotated_frame = result.plot()

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id].lower()
                conf = float(box.conf[0])

                if class_name == "fire" and conf >= CONF_THRES:
                    fire_detected = True

                if class_name == "smoke" and conf >= CONF_THRES:
                    smoke_detected = True

    if fire_detected and smoke_detected:
        status = "DANGER: FIRE + SMOKE"
    elif fire_detected:
        status = "FIRE DETECTED"
    elif smoke_detected:
        status = "SMOKE DETECTED"
    else:
        status = "NORMAL"

    cv2.putText(
        annotated_frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("YOLO Fire/Smoke Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()