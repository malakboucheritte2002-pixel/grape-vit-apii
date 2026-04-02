from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import io

app = FastAPI()

# إنشاء موديل ViT
model = models.vit_b_16(weights=None)

# نفس head المستعمل في التدريب
model.heads.head = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.heads.head.in_features, 7)
)

# تحميل weights من .pth
state_dict = torch.load("vit_best_advanced.pth", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

classes = [
    "Bacterial Leaf Spot",
    "Black Rot",
    "Downy Mildew",
    "ESCA",
    "Healthy",
    "Leaf Blight",
    "Powdery Mildew"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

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