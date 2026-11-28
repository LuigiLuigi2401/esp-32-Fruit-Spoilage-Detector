# 🍎 ESP32-CAM AI Fruit Spoilage Detector & Multi-Sensor System (v2.1.0)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyQt6](https://img.shields.io/badge/PyQt6-Modern%20UI-41CD52?style=for-the-badge&logo=qt&logoColor=white)](https://www.qt.io/)
[![ESP32-CAM](https://img.shields.io/badge/Hardware-ESP32--CAM-000000?style=for-the-badge&logo=espressif&logoColor=white)](https://www.espressif.com/)
[![Version](https://img.shields.io/badge/Release-v2.1.0-blue?style=for-the-badge)](https://github.com/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

An end-to-end, real-time edge AI computer vision and IoT multi-sensor system for fruit freshness classification, gas spoilage detection, and environmental telemetry. Powered by **ESP32-CAM** MJPEG video streaming, **DHT22** (temperature/humidity) and **MQ-135** (gas spoilage) hardware integration, **PyTorch MobileNetV2** & **YOLO-World** zero-shot object detection, and modern **PyQt6** glassmorphic desktop & **Flask** web application dashboards.

---

## 📸 System Highlights

* **Multi-Object Localization & Batching**: Localizes multiple fruits simultaneously on live stream feeds and processes regions of interest in a single batched PyTorch tensor forward pass (~22ms CPU latency).
* **Multi-Sensor Environmental Telemetry (v2.1.0)**: Reads ambient temperature and humidity via DHT22 (GPIO 15) and detects volatile spoilage gases using an MQ-135 sensor (GPIO 13 / ADC2) with ADC2 Wi-Fi pause protection.
* **Temporal Multi-Object Anti-Jitter Tracking**: Utilizes IoU spatial matching, 4-frame noise persistence grace periods, and Exponential Moving Average (EMA) coordinate smoothing ($\alpha = 0.35$) to eliminate bounding box flickering.
* **Out-Of-Distribution Non-Fruit Rejection**: Rejects non-fruit background objects (wires, keyboards, monitors) using geometric aspect-ratio constraints ($0.25 \le w/h \le 3.8$) and Softmax logit margin thresholding ($\Delta P \ge 0.12$).
* **Fruitbox YOLO-World Live Dashboard**: Provides open-vocabulary multi-object detection paired with real-time sensor plotting and CSV spoilage logging (`src/fruitbox/dashboard.py`).
* **Hardware Interleaving & Provisioning**: Controls ESP32-CAM Flash LED brightness and stream resolution dynamically over HTTP, with NVS persistent Wi-Fi storage and UDP Discovery.

---

## 📐 System Architecture Pipeline

```mermaid
flowchart TD
    subgraph Hardware ["ESP32-CAM Multi-Sensor Unit"]
        A1["ESP32-CAM OV2640 MJPEG Stream (QVGA/VGA @ 25 FPS)"]
        A2["DHT22 Temperature & Humidity Sensor (GPIO 15)"]
        A3["MQ-135 Air Quality & Gas Sensor (GPIO 13 / ADC2)"]
    end

    subgraph Endpoints ["ESP32 HTTP Web Server"]
        B1["/stream - MJPEG Live Video Feed"]
        B2["/sensors - JSON Telemetry Endpoint"]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B2

    subgraph Vision_Pipeline ["Computer Vision & Spoilage Analysis"]
        C1["OpenCV Region Proposal & Saturation Masking"] --> C2["MobileNetV2 Batched Classifier"]
        B1 --> C1
        B1 --> C3["YOLO-World Zero-Shot Object Detector"]
    end

    subgraph Dashboards ["Desktop & Web Interfaces"]
        D1["PyQt6 Glassmorphism Desktop Application (main.py)"]
        D2["Flask Multi-Device Web Application (web_main.py)"]
        D3["Fruitbox Multi-Sensor Spoilage Dashboard (src/fruitbox/dashboard.py)"]
    end

    C2 --> D1
    C2 --> D2
    C3 --> D3
    B2 --> D3
```

---

## 📁 Repository Directory Structure

```
esp-32-Fruit-Spoilage-Detector/
├── main.py                      # Primary PyQt6 glassmorphism GUI entry point
├── web_main.py                  # Flask web application entry point (network access)
├── requirements.txt             # Python dependencies
├── README.md                    # System documentation and wiki
│
├── src/                         # Core source code package
│   ├── app/                     # PyQt6 GUI Application
│   │   └── gui_app.py           # Main window, video canvas, controls & snapshot manager
│   ├── engine/                  # Computer Vision & Deep Learning Engine
│   │   └── model.py             # FruitCNN, OpenCV region proposal, Tracker, NMS
│   ├── fruitbox/                # Fruitbox Multi-Sensor & YOLO-World Dashboard Suite (v2.1.0)
│   │   ├── dashboard.py         # Flask live video + DHT22/MQ135 dashboard
│   │   ├── monitor.py           # Continuous async monitoring & telemetry logger
│   │   ├── capture_esp32.py     # Live dataset sample grabber
│   │   └── step1_detect.py ...  # Fine-tuning and transfer learning pipeline scripts
│   └── utils/                   # Shared utility modules
│
├── docs/                        # Project Documentation & Reports
│   ├── figures/                 # SVG & PNG Report Figures (Confusion matrix, 2D plane, etc.)
│   │   ├── classification_2d_plane.svg
│   │   ├── confusion_matrix.svg
│   │   ├── learning_curves.svg
│   │   └── resolution_benchmark.svg
│   └── reports/                 # Project Progress Reports & Literature Reviews
│
├── models/                      # Trained Model Artifacts
│   └── fruit_classifier.pth     # PyTorch MobileNetV2 fine-tuned weights
│
├── firmware/                    # Hardware Microcontroller Code
│   ├── ESP32Cam_WebServer/      # ESP32-CAM Arduino C++ Web Server (Multi-sensor v2.1.0)
│   │   └── ESP32Cam_WebServer.ino
│   └── libraries/               # Required DHT & Adafruit Arduino C++ Sensor Libraries
│
├── training/                    # Neural Network Training Pipelines
├── evaluation/                  # Evaluation & Benchmarking Scripts
└── snapshots/                   # Saved camera snapshots and captured ROIs
```

---

## ⚡ Quick Start & Installation

### 1. Hardware Setup & ESP32 Firmware Flashing
1. Connect DHT22 data pin to `GPIO 15` and MQ-135 analog output to `GPIO 13` on the ESP32-CAM.
2. Open [`firmware/ESP32Cam_WebServer/ESP32Cam_WebServer.ino`](file:///d:/Projects/Arduino/FruitClassification/firmware/ESP32Cam_WebServer/ESP32Cam_WebServer.ino) in Arduino IDE or compile via `arduino-cli`.
3. Include libraries located in `firmware/libraries/` (`DHT_sensor_library`, `Adafruit_Unified_Sensor`).
4. Select board **AI Thinker ESP32-CAM** and flash the firmware over serial.

#### 📶 Dynamic Wi-Fi Provisioning
* **Option A: Python Serial CLI Tool (Over USB)**:
  ```bash
  python -m src.cli.wifi_config --ssid "YourWiFiName" --password "YourPassword"
  ```
* **Option B: Fallback Smartphone Access Point**:
  If Wi-Fi connection fails, connect to hotspot `ESP32-CAM-Setup`, open `http://192.168.4.1`, and save your network credentials.

---

### 2. Desktop & Web Application Launch

#### Option A: Modern Desktop Application (PyQt6)
```bash
python main.py
```

#### Option B: Fruitbox Multi-Sensor & Vision Dashboard (v2.1.0)
```bash
python -m src.fruitbox.dashboard
```
Open `http://localhost:5000` to view real-time YOLO-World fruit localization, live temperature, humidity, gas concentration graphs, and spoilage risk warnings.

---

## 📊 Performance Benchmarks & Figures

### **1. MobileNetV2 Training Convergence (20 Epochs)**
![Learning Curves](docs/figures/learning_curves.png)
*Figure 1: Cross-entropy loss and top-1 accuracy convergence over 20 training epochs.*

### **2. Confusion Matrix under Compression Stream Noise**
![Confusion Matrix](docs/figures/confusion_matrix.png)
*Figure 2: Model achieving 98.3% classification accuracy across 7 categories under simulated ESP32 JPEG compression noise.*

### **3. 2D PCA Feature Subspace**
![2D Classification Plane](docs/figures/classification_2d_plane.png)
*Figure 3: 2D Principal Component Analysis (PCA) feature subspace demonstrating cluster separation between fresh, rotten, and non-fruit categories.*

### **4. Hardware Resolution & Latency Benchmarks**
![Hardware Benchmarks](docs/figures/resolution_benchmark.png)
*Figure 4: Frame rate (FPS) vs PyTorch CPU inference latency across stream resolutions.*

---

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.
