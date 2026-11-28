from datetime import datetime
from pathlib import Path
import requests

ESP32_IP = "192.168.137.49"
LABEL = "guava_fresh"

save_dir = Path("esp32_photos") / LABEL
save_dir.mkdir(parents=True, exist_ok=True)
count = len(list(save_dir.glob("*.jpg")))

print(f"Saving to {save_dir}. Press Enter to capture, type q + Enter to quit.")
while input() != "q":
    try:
        r = requests.get(f"http://{ESP32_IP}/capture", timeout=15)
        name = f"{LABEL}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        (save_dir / name).write_bytes(r.content)
        count += 1
        print(f"Saved #{count}: {name}")
    except Exception as e:
        print("Failed:", e)