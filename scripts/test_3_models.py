import cv2
import time
from pathlib import Path
from ultralytics import YOLO

# ===================== CẤU HÌNH MODEL =====================
MODELS = [
    {
        "name": "Model 1 - best_nano_111",
        "path": Path(r"D:\fire-detection-yolo\models\best_nano_111.pt"),
        "imgsz": 416,
        "conf": 0.28,
    },
    {
        "name": "Model 2 - YOLO11s 512 aug",
        "path": Path(r"D:\fire-detection-yolo\runs\detect\runs\fire_smoke_yolo11s_512_aug\weights\best.pt"),
        "imgsz": 416,
        "conf": 0.28,
    },
    {
        "name": "Model 3 - YOLO11n old b16",
        "path": Path(r"D:\fire-detection-yolo\runs\detect\runs\fire_smoke_yolo_gpu_b16\weights\best.pt"),
        "imgsz": 416,
        "conf": 0.28,
    },
]

CAMERA_INDEX = 0
DISPLAY_WIDTH = 480
DISPLAY_HEIGHT = 360

# ===================== KIỂM TRA MODEL =====================
loaded_models = []

for item in MODELS:
    if not item["path"].exists():
        raise FileNotFoundError(f"Không tìm thấy model: {item['path']}")

    print(f"Loading {item['name']}")
    model = YOLO(str(item["path"]))

    loaded_models.append({
        "name": item["name"],
        "model": model,
        "imgsz": item["imgsz"],
        "conf": item["conf"],
    })

# ===================== MỞ CAMERA =====================
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Không mở được webcam. Thử đổi CAMERA_INDEX = 1 hoặc 2.")

print("Đang chạy 3 model cùng lúc. Nhấn ESC để thoát.")

prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Không đọc được frame từ webcam.")
        break

    output_frames = []

    for item in loaded_models:
        model = item["model"]
        model_name = item["name"]
        imgsz = item["imgsz"]
        conf_thres = item["conf"]

        start = time.time()

        results = model.predict(
            frame,
            conf=conf_thres,
            imgsz=imgsz,
            device=0,
            verbose=False
        )

        infer_time = time.time() - start

        result = results[0]
        annotated = result.plot()

        fire_detected = False
        smoke_detected = False
        max_fire_conf = 0.0
        max_smoke_conf = 0.0

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id].lower()
                box_conf = float(box.conf[0])

                if class_name in ["fire", "flame"]:
                    fire_detected = True
                    max_fire_conf = max(max_fire_conf, box_conf)

                if class_name == "smoke":
                    smoke_detected = True
                    max_smoke_conf = max(max_smoke_conf, box_conf)

        if fire_detected and smoke_detected:
            status = "DANGER"
        elif fire_detected:
            status = "FIRE"
        elif smoke_detected:
            status = "SMOKE"
        else:
            status = "NORMAL"

        annotated = cv2.resize(annotated, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        cv2.rectangle(annotated, (0, 0), (DISPLAY_WIDTH, 90), (0, 0, 0), -1)

        cv2.putText(
            annotated,
            model_name,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"Status: {status}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"fire={max_fire_conf:.2f} smoke={max_smoke_conf:.2f} time={infer_time*1000:.1f}ms",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        output_frames.append(annotated)

    # Ghép 3 khung hình nằm ngang
    combined = cv2.hconcat(output_frames)

    current_time = time.time()
    fps = 1.0 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    cv2.putText(
        combined,
        f"Overall FPS: {fps:.2f} | ESC to exit",
        (20, combined.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Compare 3 YOLO Models - Realtime Camera", combined)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()