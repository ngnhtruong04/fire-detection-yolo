from pathlib import Path
import csv
from multiprocessing import freeze_support
from ultralytics import YOLO

# ===================== CẤU HÌNH DATASET =====================
DATA_YAML = r"D:\fire-detection-yolo\fire-and-smoke-detection-2\data.yaml"

# Chọn "val" hoặc "test"
SPLIT = "val"

IMG_SIZE = 512
DEVICE = 0

# Để tránh lỗi multiprocessing trên Windows
WORKERS = 0

# ===================== DANH SÁCH MODEL =====================
MODELS = {
    "model_1_best_nano_111": r"D:\fire-detection-yolo\models\best_nano_111.pt",

    "model_2_yolo11s_512_aug": r"D:\fire-detection-yolo\runs\detect\runs\fire_smoke_yolo11s_512_aug\weights\best.pt",

    "model_3_yolo11n_old_gpu_b16": r"D:\fire-detection-yolo\runs\detect\runs\fire_smoke_yolo_gpu_b16\weights\best.pt",
}

OUTPUT_CSV = Path(r"D:\fire-detection-yolo\compare_3_models_result.csv")


def safe_float(value):
    try:
        return round(float(value), 6)
    except Exception:
        return None


def main():
    rows = []

    for model_name, model_path in MODELS.items():
        model_path = Path(model_path)

        print("\n" + "=" * 70)
        print(f"Đang test model: {model_name}")
        print(f"Path: {model_path}")
        print("=" * 70)

        if not model_path.exists():
            print(f"Không tìm thấy model: {model_path}")
            continue

        model = YOLO(str(model_path))

        metrics = model.val(
            data=DATA_YAML,
            split=SPLIT,
            imgsz=IMG_SIZE,
            device=DEVICE,
            workers=WORKERS,
            name=f"val_{model_name}",
            plots=True,
            verbose=True
        )

        row = {
            "model": model_name,
            "model_path": str(model_path),
            "split": SPLIT,
            "imgsz": IMG_SIZE,
            "precision_all": safe_float(metrics.box.mp),
            "recall_all": safe_float(metrics.box.mr),
            "map50_all": safe_float(metrics.box.map50),
            "map50_95_all": safe_float(metrics.box.map),
        }

        names = model.names

        try:
            for class_id, class_name in names.items():
                class_result = metrics.box.class_result(class_id)

                row[f"{class_name}_precision"] = safe_float(class_result[0])
                row[f"{class_name}_recall"] = safe_float(class_result[1])
                row[f"{class_name}_map50"] = safe_float(class_result[2])
                row[f"{class_name}_map50_95"] = safe_float(class_result[3])
        except Exception as e:
            print("Không lấy được kết quả từng class tự động:", e)

        rows.append(row)

    if rows:
        all_keys = sorted(set().union(*(row.keys() for row in rows)))

        with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(rows)

        print("\n" + "=" * 70)
        print("KẾT QUẢ TỔNG HỢP")
        print("=" * 70)

        for row in rows:
            print(
                f"{row['model']}: "
                f"P={row['precision_all']}, "
                f"R={row['recall_all']}, "
                f"mAP50={row['map50_all']}, "
                f"mAP50-95={row['map50_95_all']}"
            )

        print("\nĐã lưu file CSV tại:")
        print(OUTPUT_CSV)
    else:
        print("Không có model nào được test.")


if __name__ == "__main__":
    freeze_support()
    main()