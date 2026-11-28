from ultralytics import YOLO

if __name__ == "__main__":
    # Start from the latest model (v2 already knows your webcam guava)
    model = YOLO("runs/classify/runs/fruit_cls_v2/weights/best.pt")

    model.train(
        data="dataset",      # now includes your ESP32-CAM guava photos
        epochs=10,
        imgsz=224,
        batch=32,
        device="cpu",
        workers=0,
        project="runs",
        name="fruit_cls_v3", # new version - v2 stays safe
    )