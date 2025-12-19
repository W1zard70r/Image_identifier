from fastapi import FastAPI, UploadFile, File
from torchvision import models, transforms
from PIL import Image
from contextlib import asynccontextmanager

import torch
import torch.nn as nn
import io

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
model = models.resnet18()


@asynccontextmanager
async def lifespan(app: FastAPI):
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)

    model.load_state_dict(torch.load('models/cifar_resnet18.pth', map_location='cpu'))
    model.eval()
    print("Модель успешно загружена!")
    yield


app = FastAPI(lifespan=lifespan)

preprocess = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])



@app.post("/predict")
async def root(file : UploadFile = File(...)):

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    input_tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_tensor)

        _, predicted = torch.max(outputs, 1)

        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence = probabilities[0][predicted.item()].item()
    return {
        "class": classes[predicted.item()],
        "confidence": round(confidence, 4),
        "all_probabilities": {classes[i]: round(probabilities[0][i].item(), 4) for i in range(10)}
    }


@app.get("/")
async def root():
    return {"status": "fine"}