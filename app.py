import gradio as gr
import torch
import json
import numpy as np
from PIL import Image
from src.model import build_model

DEVICE = "cpu"
IMAGE_SIZE = 224

# ---------- LOAD FILES ----------
with open("labels.json") as f:
    LABELS = json.load(f)

with open("remedies.json") as f:
    REMEDIES = json.load(f)

# ---------- LOAD MODEL ----------
model = build_model(len(LABELS))
model.load_state_dict(torch.load("model.pth", map_location=DEVICE))
model.eval()

# ---------- PREPROCESS ----------
def preprocess(img):
    img = img.convert("RGB").resize((224, 224))
    img = np.array(img) / 255.0

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img = (img - mean) / std
    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()
    return img

# ---------- PREDICT ----------
def predict(image):
    x = preprocess(image)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    idx = torch.argmax(probs).item()
    confidence = probs[idx].item()

    label = LABELS[idx]
    remedy = REMEDIES.get(label, "No remedy available")

    return (
        f"🦠 Disease: {label}\n"
        f"📊 Confidence: {confidence:.2%}\n\n"
        f"🌱 Recommended Action:\n{remedy}"
    )

# ---------- UI ----------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="🌾 Crop Disease Detection AI",
    description="Upload a leaf image to detect disease and get treatment advice"
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )
