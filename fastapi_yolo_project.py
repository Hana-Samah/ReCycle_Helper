"""
FastAPI + YOLO integration with dual camera + responsive design

Features:
- Capture from front/back camera (switchable)
- Upload images
- Detect objects using YOLO
- Determine if recyclable or not
- Fully responsive for all devices
"""

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io, base64, os, uvicorn

MODEL_PATH = os.path.join("my_model", "my_model.pt")
CONFIDENCE_THRESHOLD = 0.25
MAX_IMAGE_SIZE = 6_000_000

app = FastAPI(title="YOLO Recyclable Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = "static"
os.makedirs(STATIC_DIR, exist_ok=True)

INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Recyclable Detector ♻️</title>
<style>
  body {
    font-family: 'Segoe UI', sans-serif;
    margin: 0; padding: 0;
    display: flex; flex-direction: column;
    align-items: center; justify-content: flex-start;
    min-height: 100vh; background: #f5f7fa;
  }
  header {
    background: #0078d7; color: white;
    width: 100%; padding: 15px; text-align: center;
    font-size: 1.4em; font-weight: bold;
  }
  main { width: 95%; max-width: 600px; margin-top: 20px; text-align: center; }
  .btn {
    background: #0078d7; color: white; border: none;
    padding: 10px 16px; margin: 5px;
    border-radius: 6px; cursor: pointer;
    font-size: 1em; transition: 0.3s;
  }
  .btn:hover { background: #005a9e; }
  video, canvas, img {
    width: 100%; max-width: 100%;
    border-radius: 10px; margin-top: 10px;
    box-shadow: 0 0 8px rgba(0,0,0,0.15);
  }
  #detections p { font-size: 1em; margin: 6px 0; }
  .recycle { color: green; font-weight: bold; }
  .norecycle { color: red; font-weight: bold; }
  footer { margin-top: auto; padding: 15px; font-size: 0.9em; color: #666; }
</style>
</head>
<body>
<header>♻️ Recyclable Object Detector</header>
<main>
  <h3>Upload or Use Camera</h3>
  <input type="file" id="fileInput" accept="image/*" style="margin-bottom:10px;" />
  <button class="btn" id="uploadBtn">Upload & Detect</button>
  <hr/>
  <video id="video" autoplay playsinline></video>
  <div>
    <button class="btn" id="startCam">Start Camera</button>
    <button class="btn" id="switchCam">Switch Camera</button>
    <button class="btn" id="snapBtn">Capture</button>
  </div>
  <canvas id="canvas" style="display:none;"></canvas>
  <h3>Results</h3>
  <div id="detections"></div>
  <img id="result-img" />
</main>
<footer>Built with FastAPI + YOLOv8</footer>

<script>
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const startCam = document.getElementById('startCam');
const switchCam = document.getElementById('switchCam');
const snapBtn = document.getElementById('snapBtn');
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const resultImg = document.getElementById('result-img');
const detDiv = document.getElementById('detections');
let stream;
let usingFront = false;

uploadBtn.onclick = async () => {
  if (!fileInput.files.length) return alert('Choose an image first');
  const file = fileInput.files[0];
  const form = new FormData();
  form.append('image', file);
  detDiv.innerHTML = 'Processing...';
  resultImg.src = '';
  const res = await fetch('/predict', { method: 'POST', body: form });
  showResult(await res.json());
};

async function startCamera() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    video.srcObject = null;
    startCam.textContent = 'Start Camera';
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: usingFront ? 'user' : 'environment' }
    });
    video.srcObject = stream;
    startCam.textContent = 'Stop Camera';
  } catch (e) {
    alert('Camera error: ' + e.message);
  }
}

switchCam.onclick = () => {
  usingFront = !usingFront;
  if (stream) startCamera();
};

startCam.onclick = startCamera;

snapBtn.onclick = async () => {
  if (!stream) return alert('Start camera first');
  const ctx = canvas.getContext('2d');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.drawImage(video, 0, 0);
  canvas.toBlob(async (blob) => {
    const form = new FormData();
    form.append('image', blob, 'capture.jpg');
    detDiv.innerHTML = 'Processing...';
    resultImg.src = '';
    const res = await fetch('/predict', { method: 'POST', body: form });
    showResult(await res.json());
  }, 'image/jpeg');
};

function showResult(j) {
  detDiv.innerHTML = '';
  if (j.error) return detDiv.innerHTML = '<p style="color:red">'+j.error+'</p>';
  if (j.detections && j.detections.length) {
    j.detections.forEach(d => {
      const p = document.createElement('p');
      const c = d.recyclable ? 'recycle' : 'norecycle';
      p.innerHTML = `${d.class} (${(d.confidence*100).toFixed(1)}%) → <span class="${c}">${d.status}</span>`;
      detDiv.appendChild(p);
    });
  } else {
    detDiv.innerHTML = '<p class="norecycle">🚫 No object detected — Not recyclable</p>';
  }
  if (j.image_base64) resultImg.src = 'data:image/jpeg;base64,' + j.image_base64;
}
</script>
</body>
</html>
"""

index_path = os.path.join(STATIC_DIR, 'index.html')
with open(index_path, 'w', encoding='utf-8') as f:
    f.write(INDEX_HTML)

app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')

print("🔄 Loading YOLO model...")
model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
print("✅ Model ready" if model else "⚠️ Model not found!")

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(open(index_path, 'r', encoding='utf-8').read())

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        if len(contents) > MAX_IMAGE_SIZE:
            return JSONResponse({'error': 'Image too large'}, status_code=400)

        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img_np = np.array(img)
        if not model:
            return JSONResponse({'error': 'Model not loaded'}, status_code=500)

        results = model(img_np, conf=CONFIDENCE_THRESHOLD, verbose=False)
        res0 = results[0]
        boxes = getattr(res0, "boxes", None)
        recyclable_classes = {'bottle','can','carton','cup','paper'}

        detections = []
        if boxes is not None and len(boxes) > 0:
            for b in boxes:
                cls = int(b.cls[0]) if hasattr(b.cls, "__len__") else int(b.cls)
                conf = float(b.conf[0]) if hasattr(b.conf, "__len__") else float(b.conf)
                xyxy = b.xyxy[0].tolist() if hasattr(b.xyxy, "__len__") else b.xyxy.tolist()
                name = res0.names[cls]
                is_recyclable = name in recyclable_classes
                status = "♻️ Recyclable" if is_recyclable else "🚫 Not recyclable"
                detections.append({
                    "class": name, "confidence": conf,
                    "bbox": xyxy, "recyclable": is_recyclable, "status": status
                })

        annotated_np = res0.plot()
        annotated_pil = Image.fromarray(annotated_np)
        buf = io.BytesIO()
        annotated_pil.save(buf, format="JPEG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return JSONResponse({"detections": detections, "image_base64": img_b64})
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)

if __name__ == "__main__":
    uvicorn.run("fastapi_yolo_project:app", host="0.0.0.0", port=8000, reload=True)
