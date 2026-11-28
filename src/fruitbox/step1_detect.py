import cv2
from ultralytics import YOLOWorld

PROMPTS = [
    "apple", "banana", "orange", "mango", "strawberry",
    "grape", "pomegranate", "guava", "lemon", "lime",
    "pear", "peach", "kiwi", "pineapple", "watermelon",
    "papaya", "plum", "cherry", "apricot", "fig", "fruit",
]

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(PROMPTS)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

DETECT_EVERY = 5      # run the model on 1 of every 3 frames
frame_count = 0
last_boxes = []       # remember the boxes between detections

while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from webcam")
        break

    # Only run the model every few frames (the slow part)
    if frame_count % DETECT_EVERY == 0:
        results = model.predict(frame, imgsz=320, conf=0.15, verbose=False)
        last_boxes = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            last_boxes.append((x1, y1, x2, y2, float(box.conf[0])))
    frame_count += 1

    # Draw the most recent boxes on every frame (cheap)
    for x1, y1, x2, y2, score in last_boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"fruit {score:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Fruit finder (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
