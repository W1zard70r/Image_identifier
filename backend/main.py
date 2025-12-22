from .database import engine, Base, get_db, AsyncSession
from .db_models import PredictResult

from fastapi import FastAPI, UploadFile, File, Depends
from fastapi.exceptions import HTTPException
from torchvision import models, transforms
from PIL import Image
from contextlib import asynccontextmanager
import logging
import torch
import torch.nn as nn
import io
import os

# логгирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("app.log")]
)
logger = logging.getLogger(__name__)


classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
model = models.resnet18()


@asynccontextmanager
async def lifespan(app: FastAPI):

    # загрузка бд
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # загрузка модели
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "models", "cifar_resnet18.pth")
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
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
async def predict(file : UploadFile = File(...), session: AsyncSession = Depends(get_db)):
    try:
        # чтение и обработка
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        input_tensor = preprocess(image).unsqueeze(0)

        # получение результата нейронки
        with torch.no_grad():
            outputs = model(input_tensor)

            _, predicted = torch.max(outputs, 1)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence = probabilities[0][predicted.item()].item()
    except Exception as e:
        logger.error(f"Ошибка нейросети: {str(e)}")
        raise HTTPException(status_code=422, detail=str(e))
    try:
        # добавление в бд
        class_name = classes[predicted.item()]
        new_predict = PredictResult(
            filename = file.filename,
            predicted_class = class_name,
            confidence = confidence,
        )
        session.add(new_predict)
        await session.commit()
        
        logger.info(f"Успех: {class_name} для {file.filename}")
    except Exception as e:
        logger.error(f"Ошибка БД: {e}")
        raise HTTPException(status_code=503, detail="Database error")
    return {
        "class": class_name,
        "confidence": round(confidence, 4),
        "all_probabilities": {classes[i]: round(probabilities[0][i].item(), 4) for i in range(10)}
    }


@app.get("/")
async def read_root():
    return {"status": "fine"}