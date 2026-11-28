import sys, os, csv, json, time
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, requests, torch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.engine.model import FruitCNN, CLASS_NAMES, get_default_transform, detect_and_classify_multi_objects

# ---------------- Settings ----------------
ESP32_IP = "192.168.1.31"
INTERVAL_SEC = 60            # one check per minute
MIN_CONF = 0.60              # below this the camera is "unsure"
WARN_RATIO = 1.3             # gas 30% above fresh baseline -> early warning
SPOIL_RATIO = 2.0            # gas 2x fresh baseline -> spoiled
BASELINE_SAMPLES = 5         # readings averaged for the fresh baseline

OUT_DIR = Path("monitor_output")
PHOTO_DIR = OUT_DIR / "photos"
LOG_FILE = OUT_DIR / "log.csv"
BASELINE_FILE = OUT_DIR / "baseline.json"
PHOTO_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Models ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_model = FruitCNN(num_classes=len(CLASS_NAMES)).to(device)
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "fruit_classifier.pth"))
if os.path.exists(model_path):
    cnn_model.load_state_dict(torch.load(model_path, map_location=device))
cnn_model.eval()
transform = get_default_transform()


# ---------------- ESP32 helpers ----------------
def get_photo():
    """Get one photo. Retries, because the ESP32 turns Wi-Fi off briefly to read the gas."""
    for _ in range(3):
        try:
            r = requests.get(f"http://{ESP32_IP}/capture", timeout=15)
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img
        except Exception:
            pass
        time.sleep(3)
    return None


def get_sensors():
    for _ in range(3):
        try:
            return requests.get(f"http://{ESP32_IP}:82/sensors", timeout=10).json()
        except Exception:
            time.sleep(3)
    return None


# ---------------- Camera analysis ----------------
def analyse_photo(frame):
    """Find the fruit and classify it using FruitCNN + Region Proposals. Returns (label, confidence, box) or None."""
    results = detect_and_classify_multi_objects(
        frame,
        model=cnn_model,
        transform=transform,
        device=device,
        confidence_threshold=30.0,
        min_area=800
    )
    valid = [r for r in results if "not a fruit" not in r['class'].lower()]
    if not valid:
        return None
    best = max(valid, key=lambda r: r['box'][2] * r['box'][3])
    x, y, bw, bh = best['box']
    conf = best['confidence'] / 100.0 if best['confidence'] > 1.0 else best['confidence']
    return best['class'], conf, (x, y, x + bw, y + bh)


# ---------------- Baseline ----------------
def load_or_create_baseline():
    if BASELINE_FILE.exists():
        base = json.loads(BASELINE_FILE.read_text())["gas_baseline"]
        print(f"Using saved fresh baseline: {base:.0f}")
        return base
    print(f"No baseline yet. Measuring fresh baseline ({BASELINE_SAMPLES} readings, ~{BASELINE_SAMPLES * 30}s)...")
    print("Make sure FRESH fruit is in the CLOSED box.")
    values, last_age = [], None
    while len(values) < BASELINE_SAMPLES:
        s = get_sensors()
        # only count a NEW reading (the ESP32 updates every 30 s)
        if s and s["gas_raw"] > 0 and (last_age is None or s["age_ms"] < last_age):
            values.append(s["gas_raw"])
            print(f"  baseline sample {len(values)}: {s['gas_raw']}")
        if s:
            last_age = s["age_ms"]
        time.sleep(5)
    base = sum(values) / len(values)
    BASELINE_FILE.write_text(json.dumps({"gas_baseline": base, "created": datetime.now().isoformat()}))
    print(f"Fresh baseline saved: {base:.0f}")
    return base


# ---------------- Decision ----------------
def decide(camera, gas_ratio):
    reasons = []
    cam_rotten = cam_unsure = False
    if camera is None:
        reasons.append("no fruit seen")
        cam_unsure = True
    else:
        label, conf, _ = camera
        if conf < MIN_CONF:
            cam_unsure = True
            reasons.append(f"camera unsure ({conf:.2f})")
        elif "rotten" in label.lower():
            cam_rotten = True
            reasons.append("camera sees rot")

    if gas_ratio is not None:
        if gas_ratio >= SPOIL_RATIO:
            reasons.append(f"gas very high (x{gas_ratio:.2f})")
        elif gas_ratio >= WARN_RATIO:
            reasons.append(f"gas rising (x{gas_ratio:.2f})")

    if cam_rotten or (gas_ratio is not None and gas_ratio >= SPOIL_RATIO):
        return "SPOILED", reasons
    if cam_unsure or (gas_ratio is not None and gas_ratio >= WARN_RATIO):
        return "EARLY WARNING", reasons
    return "FRESH", reasons or ["looks fresh, gas normal"]


# ---------------- Main loop ----------------
baseline = load_or_create_baseline()

new_log = not LOG_FILE.exists()
log = open(LOG_FILE, "a", newline="")
writer = csv.writer(log)
if new_log:
    writer.writerow(["time", "fruit_label", "camera_conf", "temperature", "humidity",
                     "gas_raw", "gas_ratio", "status", "reasons", "photo"])

COLORS = {"FRESH": (0, 200, 0), "EARLY WARNING": (0, 165, 255), "SPOILED": (0, 0, 255)}
print("\nMonitoring... press Ctrl+C to stop\n")

try:
    while True:
        now = datetime.now()
        frame = get_photo()
        sensors = get_sensors()

        camera = analyse_photo(frame) if frame is not None else None
        temp = sensors.get("temperature") if sensors else None
        hum = sensors.get("humidity") if sensors else None
        gas = sensors.get("gas_raw") if sensors else None
        ratio = gas / baseline if gas and gas > 0 else None

        status, reasons = decide(camera, ratio)

        photo_name = ""
        if frame is not None:
            if camera:
                label, conf, (x1, y1, x2, y2) = camera
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[status], 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[status], 2)
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS[status], 2)
            photo_name = f"{now:%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(str(PHOTO_DIR / photo_name), frame)
            cv2.imwrite(str(OUT_DIR / "latest.jpg"), frame)

        writer.writerow([now.isoformat(timespec="seconds"),
                         camera[0] if camera else "",
                         f"{camera[1]:.3f}" if camera else "",
                         temp, hum, gas,
                         f"{ratio:.2f}" if ratio else "",
                         status, "; ".join(reasons), photo_name])
        log.flush()

        cam_text = f"{camera[0]} {camera[1]:.2f}" if camera else "no fruit"
        ratio_text = f"x{ratio:.2f}" if ratio else "?"
        print(f"[{now:%H:%M:%S}] {status:13s} | {cam_text:20s} | "
              f"T={temp}C H={hum}% gas={gas} ({ratio_text}) | {', '.join(reasons)}")

        time.sleep(INTERVAL_SEC)
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    log.close()