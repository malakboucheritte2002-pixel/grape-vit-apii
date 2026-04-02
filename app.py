from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import io
import os
import requests

app = FastAPI()

# =========================
# تحميل المودال من Google Drive
# =========================
MODEL_PATH = "vit_best_advanced.pth"

if not os.path.exists(MODEL_PATH):
    print("Downloading model from Google Drive...")
    url = "https://drive.google.com/uc?export=download&id=1EYOaIZMCixjkdPEkZzpQIKSXh40Fs26B"
    r = requests.get(url)
    with open(MODEL_PATH, "wb") as f:
        f.write(r.content)
    print("Model downloaded!")

# =========================
# إنشاء مودال ViT
# =========================
model = models.vit_b_16(weights=None)

model.heads.head = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.heads.head.in_features, 7)
)

# تحميل weights
state_dict = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# =========================
# Classes
# =========================
classes = [
    "Bacterial Leaf Spot",
    "Black Rot",
    "Downy Mildew",
    "ESCA",
    "Healthy",
    "Leaf Blight",
    "Powdery Mildew"
]

# =========================
# Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# =========================
# Routes
# =========================
@app.get("/")
def home():
    return {"message": "API is working"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs).item()

    return {
        "prediction": classes[pred],
        "confidence": float(probs[0][pred])
    }