"""
Fruit Spoilage Monitor - web dashboard (fast live video)
Layout: live AI view on the left, status + readings on the right,
        charts and the last 10 checks at the bottom.

Run:    python dashboard.py     (run monitor.py in another terminal for readings)
Open:   http://localhost:5000
"""
import csv, glob, os, sys, threading, time
from collections import Counter, deque
import cv2, numpy as np, requests
from PIL import Image
import torch; torch.set_num_threads(2)          # leave CPU free for the video
from flask import Flask, Response, jsonify
from ultralytics import YOLOWorld

# Add project root to sys.path so src imports work reliably
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.engine.model import FruitCNN, CLASS_NAMES, get_default_transform, detect_and_classify_multi_objects

# ------------------------------------------------------------------ settings
ESP32_IP   = os.getenv("ESP32_IP", "192.168.1.31")     # Auto-detected active ESP32 IP
STREAM_URL = f"http://{ESP32_IP}:81/stream"   # fast MJPEG video from the camera
LOG_FILE   = os.path.join("monitor_output", "log.csv")
MIN_CONF   = 0.60                             # below this the label is "unsure"
WARN_RATIO, SPOIL_RATIO = 1.3, 2.0
DET_WEIGHTS = "yolov8s-worldv2.pt"
DET_SIZE   = 640        # detector input size: 640 = tighter, more accurate boxes (416/320 = faster)
DET_CONF   = 0.10       # detector confidence: higher = fewer wrong boxes
COLOUR_BOX_CONF = 0.85   # backup colour box is shown only if the classifier is this sure
SEND_FPS   = 20         # max frames per second sent to the browser

PROMPTS = ["apple", "banana", "orange", "grape", "guava", "jujube", "pomegranate",
           "strawberry", "mango", "pear", "lemon", "lime", "peach", "kiwi", "plum",
           "persimmon", "papaya", "fig", "apricot", "avocado", "fruit"]

# ------------------------------------------------------------------ models
print("Loading models ...")
detector = YOLOWorld(DET_WEIGHTS)
detector.set_classes(PROMPTS)

# Load 7-class PyTorch FruitCNN MobileNetV2 classifier
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_model = FruitCNN(num_classes=len(CLASS_NAMES)).to(device)
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "fruit_classifier.pth"))
if os.path.exists(model_path):
    cnn_model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Loaded FruitCNN model from {model_path}")
else:
    print(f"Warning: {model_path} not found!")
cnn_model.eval()
transform = get_default_transform()

def classify(crop):
    if crop is None or crop.size == 0:
        return "Not A Fruit", 0.0
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_crop)
    tensor = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = cnn_model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        top_prob, top_idx = torch.max(probs, dim=0)
        label = CLASS_NAMES[top_idx.item()]
        conf = top_prob.item()
    return label, conf

def colour(label, conf):
    if conf < MIN_CONF or "not a fruit" in label.lower():
        return (150, 150, 150)                                   # grey = unsure / non-fruit
    return (0, 0, 220) if "rotten" in label.lower() else (0, 190, 0)

# ------------------------------------------------------------------ shared state
lock = threading.Lock()
state = {"frame": None, "frame_id": 0, "frame_time": 0.0,   # newest camera frame
         "boxes": [], "fallback": None,                       # newest AI result
         "cam_fps": 0.0, "ai_fps": 0.0,
         "live": None}                                        # smoothed live result (label, conf)
history = deque(maxlen=6)                                     # last 6 AI results, for a steady label

def smooth(boxes, fallback):
    """Keep a label only if it appears in at least 2 of the last 6 AI results (no flicker)."""
    best = None
    if boxes:
        x1, y1, x2, y2, label, conf = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        best = (label, conf)
    elif fallback:
        best = fallback
    history.append(best if best and best[1] >= 0.35 and "not a fruit" not in best[0].lower() else None)
    labels = [h[0] for h in history if h]
    if not labels:
        return None
    label, n = Counter(labels).most_common(1)[0]
    if n < 2:
        return None
    return label, sum(h[1] for h in history if h and h[0] == label) / n

def grabber():
    """Thread 1: read the ESP32 MJPEG stream continuously and keep only the newest frame.
    The stream drops for ~1-2 s every 30 s (Wi-Fi off for the gas reading) - it reconnects."""
    while True:
        try:
            r = requests.get(STREAM_URL, stream=True, timeout=(3, 5))
            buf, n, t0 = b"", 0, time.time()
            for chunk in r.iter_content(8192):
                buf += chunk
                while True:
                    a = buf.find(b"\xff\xd8")
                    b = buf.find(b"\xff\xd9", a + 2) if a != -1 else -1
                    if a == -1 or b == -1:
                        break
                    jpg, buf = buf[a:b + 2], buf[b + 2:]
                    frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    n += 1
                    with lock:
                        state["frame"], state["frame_time"] = frame, time.time()
                        state["frame_id"] += 1
                        if time.time() - t0 >= 2:
                            state["cam_fps"], n, t0 = n / (time.time() - t0), 0, time.time()
                if len(buf) > 3_000_000:
                    buf = b""
        except Exception:
            pass
        time.sleep(0.5)                                          # reconnect

def skin_mask(img):
    """Skin-coloured pixels (HSV and YCrCb both agree) - used to ignore hands and faces."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    m1 = cv2.inRange(hsv, (0, 30, 60), (22, 180, 255))
    m2 = cv2.inRange(ycc, (0, 135, 85), (255, 175, 135))
    return cv2.bitwise_and(m1, m2)

def skin_ratio(img):
    return float(np.count_nonzero(skin_mask(img))) / max(img.shape[0] * img.shape[1], 1)

def colour_region(frame):
    """Backup locator: the largest coloured blob (fruit) on a pale background.
    Used only when YOLO-World finds no box, so a bounding box is still drawn."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 45, 50), (179, 255, 255))           # coloured, not white/black
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(skin_mask(frame)))  # ignore hands and faces
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area, ratio = bw * bh, bw / max(bh, 1)
        if 0.02 * w * h < area < 0.60 * w * h and 0.4 < ratio < 2.5:
            if best is None or area > best[2] * best[3]:
                best = (x, y, bw, bh)
    if best is None:
        return None
    x, y, bw, bh = best
    return x, y, x + bw, y + bh

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / float((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-6)

def keep_best(boxes):
    """Drop overlapping duplicate boxes, keeping the one the classifier is surest about."""
    out = []
    for b in sorted(boxes, key=lambda b: -b[5]):
        if all(iou(b, o) < 0.5 for o in out):
            out.append(b)
    return out

def ai_worker():
    """Thread 2: run candidate region localization + FruitCNN classifier, as fast as CPU allows."""
    last_id, n, t0 = -1, 0, time.time()
    while True:
        with lock:
            frame, fid = state["frame"], state["frame_id"]
        if frame is None or fid == last_id:
            time.sleep(0.01); continue
        last_id = fid
        h, w = frame.shape[:2]
        boxes, fallback = [], None

        # 1. Computer Vision Region Proposal Detector + PyTorch FruitCNN Model
        try:
            results = detect_and_classify_multi_objects(
                frame,
                model=cnn_model,
                transform=transform,
                device=device,
                confidence_threshold=30.0,
                min_area=800
            )
            for r in results:
                x, y, bw, bh = r['box']
                label = r['class']
                conf = r['confidence'] / 100.0 if r['confidence'] > 1.0 else r['confidence']
                if "not a fruit" not in label.lower() and conf >= 0.35:
                    boxes.append((x, y, x + bw, y + bh, label, conf))
        except Exception as e:
            pass

        # 2. YOLOWorld Detector backup if method 1 finds nothing
        if not boxes and detector is not None:
            try:
                det = detector.predict(frame, imgsz=DET_SIZE, conf=DET_CONF, verbose=False)[0]
                for (x1, y1, x2, y2) in (det.boxes.xyxy.cpu().numpy().astype(int) if len(det.boxes) else []):
                    pw, ph = int(0.10 * (x2 - x1)), int(0.10 * (y2 - y1))
                    if (x2 - x1) * (y2 - y1) > 0.60 * w * h:
                        continue
                    if skin_ratio(frame[y1:y2, x1:x2]) > 0.35:
                        continue
                    crop = frame[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
                    label, conf = classify(crop)
                    if "not a fruit" not in label.lower() and conf >= 0.35:
                        boxes.append((x1, y1, x2, y2, label, conf))
            except Exception:
                pass

        # 3. Colour region locator backup if still no boxes
        if not boxes:
            region = colour_region(frame)
            if region:
                x1, y1, x2, y2 = region
                label, conf = classify(frame[y1:y2, x1:x2])
                if "not a fruit" not in label.lower() and conf >= 0.35:
                    boxes.append((x1, y1, x2, y2, label, conf))

        boxes = keep_best(boxes)
        n += 1
        live = smooth(boxes, fallback)
        with lock:
            state["boxes"], state["fallback"], state["live"] = boxes, fallback, live
            if time.time() - t0 >= 2:
                state["ai_fps"], n, t0 = n / (time.time() - t0), 0, time.time()

def text_for(label, conf):
    return f"{label.replace('_', ' ')} {conf:.2f}" if conf >= MIN_CONF else f"unsure {conf:.2f}"

def draw(frame, boxes, fallback):
    w = frame.shape[1]
    fs, th = 0.8 * w / 640, max(1, round(2 * w / 640))       # text size follows resolution
    for (x1, y1, x2, y2, label, conf) in boxes:
        col = colour(label, conf)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, max(2, th + 1))
        cv2.putText(frame, text_for(label, conf), (x1 + 2, max(y1 - 8, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
    if fallback:
        label, conf = fallback
        txt = text_for(label, conf) if conf >= MIN_CONF else "no fruit / unsure"
        cv2.putText(frame, txt, (12, int(40 * w / 640)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    colour(label, conf), th, cv2.LINE_AA)
    return frame

threading.Thread(target=grabber, daemon=True).start()
threading.Thread(target=ai_worker, daemon=True).start()

# ------------------------------------------------------------------ web app
app = Flask(__name__)

@app.after_request
def add_header(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.route("/stream.mjpg")
def stream():
    """Thread 3 (per viewer): newest camera frame + newest AI boxes, sent as MJPEG video."""
    def gen():
        last = -1
        while True:
            with lock:
                frame, fid = state["frame"], state["frame_id"]
                boxes, fb = list(state["boxes"]), state["fallback"]
            if frame is None or fid == last:
                time.sleep(0.01); continue
            last = fid
            out = draw(frame.copy(), boxes, fb)
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
            time.sleep(1.0 / SEND_FPS)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/live")
def api_live():
    with lock:
        age = time.time() - state["frame_time"] if state["frame_time"] else None
        live = state["live"]
        return jsonify(cam_fps=round(state["cam_fps"], 1), ai_fps=round(state["ai_fps"], 1),
                       age=None if age is None else round(age, 1),
                       label=live[0] if live else None, conf=round(live[1], 2) if live else None)

@app.route("/api/data")
def api_data():
    rows = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return jsonify(rows[-100:])

@app.route("/")
def index():
    return PAGE.replace("{{WARN}}", str(WARN_RATIO)).replace("{{SPOIL}}", str(SPOIL_RATIO))

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fruit Spoilage Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
 *{box-sizing:border-box} body{margin:0;background:#f3f5f8;font-family:Segoe UI,Arial,sans-serif;color:#1f2937}
 .wrap{max-width:1280px;margin:0 auto;padding:16px 24px}
 .top{display:grid;grid-template-columns:1.25fr 1fr;gap:16px;align-items:start}
 .card{background:#fff;border-radius:12px;box-shadow:0 1px 4px rgba(0,0,0,.06);padding:16px}
 .head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}
 h2{font-size:17px;margin:0;font-weight:700}
 button{background:#fff;border:1px solid #d1d5db;border-radius:8px;padding:6px 14px;cursor:pointer;font-size:13px}
 #live{width:100%;border-radius:10px;background:#111;display:block;min-height:300px;object-fit:cover}
 .small{font-size:12px;color:#6b7280;margin-top:8px}
 .right{display:flex;flex-direction:column;gap:16px}
 #banner{border-radius:10px;color:#fff;text-align:center;font-size:30px;font-weight:700;padding:18px;background:#9ca3af}
 #reason{text-align:center;font-size:13px;color:#4b5563;margin-top:10px}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:4px}
 .tile{background:#f8fafc;border-radius:8px;text-align:center;padding:14px 6px}
 .val{font-size:27px;font-weight:500} .lab{font-size:12px;color:#6b7280;margin-top:4px}
 .info{font-size:13px;color:#4b5563;margin-top:12px;line-height:1.7}
 .bottom{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
 table{width:100%;border-collapse:collapse;font-size:13px} th,td{padding:7px 8px;border-bottom:1px solid #eef0f3;text-align:left}
 th{color:#6b7280;font-weight:600}
 .pill{padding:2px 8px;border-radius:10px;color:#fff;font-size:11px;font-weight:600}
</style></head><body><div class="wrap">
<div class="top">
 <div class="card">
  <div class="head"><h2>Live view (AI detection)</h2><button id="pause">Pause</button></div>
  <img id="live" alt="waiting for camera...">
  <div class="small" id="livetime">Connecting to camera...</div>
 </div>
 <div class="right">
  <div class="card"><div id="banner">WAITING</div><div id="reason">waiting for the first check</div></div>
  <div class="card">
   <h2>Readings</h2>
   <div class="grid">
    <div class="tile"><div class="val" id="t">--</div><div class="lab">Temperature (&deg;C)</div></div>
    <div class="tile"><div class="val" id="h">--</div><div class="lab">Humidity (%)</div></div>
    <div class="tile"><div class="val" id="r">--</div><div class="lab">Gas vs fresh</div></div>
    <div class="tile"><div class="val" id="g">--</div><div class="lab">Gas (raw)</div></div>
   </div>
   <div class="info">Last AI result: <span id="ai">--</span><br>Last check: <span id="last">--</span></div>
  </div>
 </div>
</div>
<div class="bottom">
 <div class="card"><h2>Gas level vs fresh baseline</h2><canvas id="gas" height="150"></canvas></div>
 <div class="card"><h2>Temperature &amp; humidity</h2><canvas id="clim" height="150"></canvas></div>
</div>
<div class="card" style="margin-top:16px"><h2>Last 10 checks</h2>
 <table><thead><tr><th>Time</th><th>Fruit</th><th>Status</th><th>Temp</th><th>Hum.</th><th>Gas (ratio)</th></tr></thead>
 <tbody id="rows"></tbody></table></div>
</div>
<script>
const COL={"FRESH":"#16a34a","EARLY WARNING":"#f59e0b","SPOILED":"#dc2626"};
const $=id=>document.getElementById(id);
const nice=s=>(s||'').replace('_',' ');
// ---------- live view: continuous MJPEG video from the dashboard
let paused=false; const img=$('live');
function startLive(){ img.src='/stream.mjpg?t='+Date.now(); }
img.onerror=()=>{ if(!paused) setTimeout(startLive,2000); };
$('pause').onclick=()=>{ paused=!paused; $('pause').textContent=paused?'Resume':'Pause';
  if(paused){ img.src=''; $('livetime').textContent='Paused'; } else startLive(); };
startLive();
setInterval(async()=>{ if(paused) return;
  try{ const s=await (await fetch('/api/live')).json();
   if(s.age===null) $('livetime').textContent='Connecting to camera...';
   else if(s.age>3){ $('livetime').textContent='Camera reconnecting (gas reading)...'; if(s.age>15) liveOK=false; }
   else{ $('livetime').textContent='Live - '+new Date().toLocaleTimeString()+'  |  camera '+s.cam_fps+' fps, AI '+s.ai_fps+' fps';
     liveStatus(s); }
  }catch(e){} },1000);
// ---------- status from the LIVE camera result + latest gas ratio (same rule as monitor.py)
let lastRatio=null, liveOK=false;
function liveStatus(s){
  liveOK=true;
  let st, why=[];
  const labelLower = s.label ? s.label.toLowerCase() : '';
  const rotten = s.label && labelLower.includes('rotten');
  const notFruit = !s.label || labelLower.includes('not a fruit');

  if(notFruit) why.push('no fruit seen');
  else if(rotten) why.push('camera sees rot');

  if(lastRatio!==null && lastRatio>={{SPOIL}}) why.push('gas x'+lastRatio.toFixed(2));
  else if(lastRatio!==null && lastRatio>={{WARN}}) why.push('gas rising x'+lastRatio.toFixed(2));

  if((!notFruit && rotten) || (lastRatio!==null && lastRatio>={{SPOIL}})) st='SPOILED';
  else if(notFruit || (lastRatio!==null && lastRatio>={{WARN}})) st='EARLY WARNING';
  else { st='FRESH'; why=['looks fresh, gas normal']; }

  $('banner').textContent=st; $('banner').style.background=COL[st];
  $('reason').textContent=why.join(', ');
  $('ai').textContent=(s.label && !notFruit)? nice(s.label)+' ('+Math.round(s.conf*100)+'% sure)' : 'no fruit seen';
}
// ---------- charts
let gasChart=null, climChart=null;
if(window.Chart){
 gasChart=new Chart($('gas'),{type:'line',data:{labels:[],datasets:[
  {label:'gas ratio',data:[],borderColor:'#2563eb',tension:.3,pointRadius:0},
  {label:'warning {{WARN}}',data:[],borderColor:'#f59e0b',borderDash:[6,4],pointRadius:0},
  {label:'spoiled {{SPOIL}}',data:[],borderColor:'#dc2626',borderDash:[6,4],pointRadius:0}]},
  options:{animation:false,plugins:{legend:{labels:{boxWidth:12}}},scales:{y:{suggestedMin:0.8,suggestedMax:2.2}}}});
 climChart=new Chart($('clim'),{type:'line',data:{labels:[],datasets:[
  {label:'temperature (\\u00b0C)',data:[],borderColor:'#ef4444',tension:.3,pointRadius:0,yAxisID:'y'},
  {label:'humidity (%)',data:[],borderColor:'#0ea5e9',tension:.3,pointRadius:0,yAxisID:'y1'}]},
  options:{animation:false,plugins:{legend:{labels:{boxWidth:12}}},
   scales:{y:{position:'left'},y1:{position:'right',grid:{drawOnChartArea:false}}}}});
}
const f1=v=>(v===''||v==null||isNaN(+v))?'--':(+v).toFixed(1);

async function refresh(){
 try{
  const d=await (await fetch('/api/data')).json(); if(!d.length) return;
  const r=d[d.length-1], st=(r.status||'').toUpperCase();
  lastRatio = r.gas_ratio ? +r.gas_ratio : null;
  if(!liveOK){ $('banner').textContent=st||'WAITING'; $('banner').style.background=COL[st]||'#9ca3af';
    $('reason').textContent=r.reasons||''; }
  $('t').textContent=f1(r.temperature); $('h').textContent=f1(r.humidity);
  $('r').textContent=r.gas_ratio?'x'+(+r.gas_ratio).toFixed(2):'--'; $('g').textContent=r.gas_raw||'--';
  const c=+r.camera_conf; if(!liveOK) $('ai').textContent=r.fruit_label?nice(r.fruit_label)+' ('+Math.round(c*100)+'% sure)':'no fruit seen';
  $('last').textContent=r.time||'--';
  const lab=d.map(x=>(x.time||'').slice(11,16));
  if(gasChart){ gasChart.data.labels=lab; gasChart.data.datasets[0].data=d.map(x=>+x.gas_ratio||null);
   gasChart.data.datasets[1].data=d.map(()=>{{WARN}}); gasChart.data.datasets[2].data=d.map(()=>{{SPOIL}}); gasChart.update(); }
  if(climChart){ climChart.data.labels=lab; climChart.data.datasets[0].data=d.map(x=>+x.temperature||null);
   climChart.data.datasets[1].data=d.map(x=>+x.humidity||null); climChart.update(); }
  $('rows').innerHTML=d.slice(-10).reverse().map(x=>{const s=(x.status||'').toUpperCase();
   return `<tr><td>${(x.time||'').slice(11)}</td><td>${nice(x.fruit_label)||'-'}</td>
   <td><span class="pill" style="background:${COL[s]||'#9ca3af'}">${s||'-'}</span></td>
   <td>${f1(x.temperature)}</td><td>${f1(x.humidity)}</td><td>${x.gas_raw||'-'} (x${x.gas_ratio||'?'})</td></tr>`}).join('');
 }catch(e){ console.log(e); }
}
refresh(); setInterval(refresh,10000);
</script></body></html>"""

if __name__ == "__main__":
    print("Dashboard running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
