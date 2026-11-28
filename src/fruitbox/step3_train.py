from ultralytics import YOLO

# The "if __name__" line is needed on Windows, otherwise training crashes
if __name__ == "__main__":
    # Start from a small pre-trained classifier (downloads ~6 MB)
    model = YOLO("yolo11n-cls.pt")

    model.train(
        data="dataset",      # our folder with train/ and val/
        epochs=20,           # 20 passes over the training photos
        imgsz=224,           # image size the model sees
        batch=32,            # photos processed at once
        device="cpu",        # no GPU on this laptop
        workers=0,           # safer on Windows
        project="runs",
        name="fruit_cls",    # results go to runs/fruit_cls/
    )