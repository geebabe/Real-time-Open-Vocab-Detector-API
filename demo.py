# app/main.py
from fastapi import FastAPI, UploadFile, File
from app.schemas import DetectRequest
from app.services.detector import detector

app = FastAPI()

@app.post("/detect")
async def detect(image: UploadFile = File(...), classes: str = ""):
    class_list = classes.split(",")

    img_bytes = await image.read()

    results = detector.predict(img_bytes, class_list)

    return results
