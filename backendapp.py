from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import timm
from torchvision import transforms
import io

app = FastAPI(title="DermAI Thesis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Change to your Vercel URL later for better security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your best model (from the notebook)
MODEL_PATH = "swinv2_base_window8_256.ms_in1k_best.pth"
model = timm.create_model('swinv2_base_window8_256.ms_in1k', pretrained=False, num_classes=7)
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

CLASS_NAMES = ['Melanoma (MEL)', 'Nevus (NV)', 'Basal Cell Carcinoma (BCC)',
               'Actinic Keratosis (AKIEC)', 'Benign Keratosis (BKL)',
               'Dermatofibroma (DF)', 'Vascular Lesion (VASC)']

MALIGNANT = [True, False, True, True, False, False, False]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
    
    predictions = []
    for i, prob in enumerate(probs):
        predictions.append({
            "name": CLASS_NAMES[i],
            "prob": round(float(prob) * 100, 2),
            "malignant": MALIGNANT[i]
        })
    
    predictions.sort(key=lambda x: x["prob"], reverse=True)
    return {"predictions": predictions}