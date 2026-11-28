import cv2
import numpy as np
import requests
from ultralytics import YOLO, YOLOWorld

ESP32_IP = "192.168.137.49"
MODEL_PATH = "runs/classify/runs/fruit_cls_v3/weights/best.pt"   # check folder name

PROMPTS = [
    "apple", "banana", "orange", "mango", "strawberry",
    "grape", "pomegranate", "guava", "lemon", "lime",
    "pear", "peach", "kiwi", "pineapple", "watermelon",
    "papaya", "plum", "cherry", "apricot", "fig", "fruit",
]
detector = YOLOWorld("yolov8s-worldv2.pt")
detector.set_classes(PROMPTS)
classifier = YOLO(MODEL_PATH)

MIN_CONF = 0.60
PAD = 0.10
GREEN, RED, GREY = (0, 200, 0), (0, 0, 255), (160, 160, 160)


def get_photo():
    """Ask the ESP32-CAM for one photo and turn it into an OpenCV image."""
    r = requests.get(f"http://{ESP32_IP}/capture", timeout=15)
    data = np.frombuffer(r.content, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def classify(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    pw, ph = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
    crop = frame[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
    res = classifier.predict(crop, imgsz=224, verbose=False)[0]
    return res.names[res.probs.top1], float(res.probs.top1conf)


print("Press q in the window to quit")
while True:
    try:
        frame = get_photo()
    except Exception as e:
        print("Could not get photo:", e)
        continue

    det = detector.predict(frame, imgsz=320, conf=0.15, verbose=False)[0]
    for box in det.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label, conf = classify(frame, x1, y1, x2, y2)
        if conf < MIN_CONF:
            color, text = GREY, f"unsure ({label} {conf:.2f})"
        else:
            color = RED if "rotten" in label.lower() else GREEN
            text = f"{label.replace('_', ' ')} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        print(text)

    cv2.imshow("ESP32-CAM fruit check (press q to quit)", frame)
    if cv2.waitKey(500) & 0xFF == ord("q"):   # about 1-2 photos per second
        break

cv2.destroyAllWindows()