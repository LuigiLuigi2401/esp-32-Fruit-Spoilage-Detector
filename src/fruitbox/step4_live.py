import cv2
from ultralytics import YOLO, YOLOWorld

# ---------- Model 1: finds WHERE fruit is ----------
PROMPTS = [
    "apple", "banana", "orange", "mango", "strawberry",
    "grape", "pomegranate", "guava", "lemon", "lime",
    "pear", "peach", "kiwi", "pineapple", "watermelon",
    "papaya", "plum", "cherry", "apricot", "fig", "fruit",
]
detector = YOLOWorld("yolov8s-worldv2.pt")
detector.set_classes(PROMPTS)

# ---------- Model 2: our trained classifier (WHICH fruit + fresh/rotten) ----------
classifier = YOLO("runs/classify/runs/fruit_cls_v2/weights/best.pt")

DETECT_EVERY = 3      # run the models on 1 of every 3 frames (speed)
MIN_CONF = 0.60       # below this, we say "unsure"
PAD = 0.10            # add 10% padding around each box before cropping

GREEN, RED, GREY = (0, 200, 0), (0, 0, 255), (160, 160, 160)


def classify_crop(frame, x1, y1, x2, y2):
    """Cut the box out of the frame (with padding) and ask Model 2 what it is."""
    h, w = frame.shape[:2]
    pw, ph = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
    x1, y1 = max(0, x1 - pw), max(0, y1 - ph)
    x2, y2 = min(w, x2 + pw), min(h, y2 + ph)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, 0.0
    result = classifier.predict(crop, imgsz=224, verbose=False)[0]
    label = result.names[result.probs.top1]      # e.g. "guava_fresh"
    conf = float(result.probs.top1conf)          # e.g. 0.94
    return label, conf


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
last_results = []     # remember boxes + labels between detections

while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from webcam")
        break

    if frame_count % DETECT_EVERY == 0:
        det = detector.predict(frame, imgsz=320, conf=0.15, verbose=False)[0]
        last_results = []
        for box in det.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label, conf = classify_crop(frame, x1, y1, x2, y2)
            if label:
                last_results.append((x1, y1, x2, y2, label, conf))
    frame_count += 1

    for x1, y1, x2, y2, label, conf in last_results:
        if conf < MIN_CONF:
            color, text = GREY, f"unsure ({label} {conf:.2f})"
        else:
            color = RED if label.endswith("_rotten") else GREEN
            text = f"{label.replace('_', ' ')} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Fruit freshness (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()