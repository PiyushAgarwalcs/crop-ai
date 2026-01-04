import torch
import json
import torchvision.transforms as T
from PIL import Image

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.models.model import build_model
DEVICE = "cpu"
NUM_CLASSES = 15

with open("labels.json") as f:
    LABELS = json.load(f)

with open("remedies.json") as f:
    REMEDIES = json.load(f)

model = build_model(NUM_CLASSES)
model.load_state_dict(torch.load("model.pth", map_location=DEVICE))
model.eval()

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

@torch.no_grad()
def predict(image: Image.Image):
    x = transform(image).unsqueeze(0)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]

    idx = probs.argmax().item()
    conf = probs[idx].item()

    label = LABELS[idx]
    remedy = REMEDIES.get(label, "No remedy available")

    return f"""
🦠 Disease: {label}
📊 Confidence: {conf:.2%}

🌱 Remedy:
{remedy}
"""
