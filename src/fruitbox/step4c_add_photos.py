import random
from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLOWorld

SRC_DIR = Path("esp32_photos") / "guava_fresh"   # ESP32-CAM photos (changed)
LABEL = "guava_fresh"
PREFIX = "esp32"               # file name prefix, so the webcam "my_" photos aren't overwritten (changed)
OUT_DIR = Path("dataset")
VAL_RATIO = 0.2
MAX_SIZE = 320
PAD = 0.10
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}

random.seed(7)

PROMPTS = [
    "apple", "banana", "orange", "mango", "strawberry",
    "grape", "pomegranate", "guava", "lemon", "lime",
    "pear", "peach", "kiwi", "pineapple", "watermelon",
    "papaya", "plum", "cherry", "apricot", "fig", "fruit",
]
detector = YOLOWorld("yolov8s-worldv2.pt")
detector.set_classes(PROMPTS)

images = [p for p in SRC_DIR.iterdir() if p.suffix.lower() in IMAGE_TYPES]
random.shuffle(images)
n_val = int(len(images) * VAL_RATIO)
print(f"Found {len(images)} photos in {SRC_DIR}")

for i, path in enumerate(images):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")

    # Crop the fruit exactly like the live app does (biggest detected box)
    det = detector.predict(img, imgsz=640, conf=0.15, verbose=False)[0]
    if len(det.boxes) > 0:
        boxes = [tuple(map(int, b.xyxy[0])) for b in det.boxes]
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        pw, ph = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
        img = img.crop((max(0, x1 - pw), max(0, y1 - ph),
                        min(img.width, x2 + pw), min(img.height, y2 + ph)))
        note = "cropped"
    else:
        note = "no box found, using full photo"

    img.thumbnail((MAX_SIZE, MAX_SIZE))
    split = "val" if i < n_val else "train"
    dst = OUT_DIR / split / LABEL / f"{PREFIX}_{LABEL}_{i:04d}.jpg"   # (changed)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=90)
    print(f"{split:5s} {note:32s} {path.name}")

print(f"\nDone! Added {len(images) - n_val} to train and {n_val} to val as '{LABEL}'")