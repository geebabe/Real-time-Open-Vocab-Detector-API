import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from app.schemas import DetectionResponse, LatencyBreakdown
from app.services.detector import detector_service
from app.services.preprocess import preprocess_image, postprocess_results
from app.core.config import settings

app = FastAPI(title=settings.PROJECT_NAME)

@app.on_event("startup")
def startup_event():
    # Trigger model loading
    _ = detector_service

@app.post("/detect", response_model=DetectionResponse)
async def detect(
    image: UploadFile = File(...),
    classes: str = Form(...)
):
    logger.info(f"Received detection request for classes: {classes}")
    t_start = time.perf_counter()
    
    class_list = [c.strip() for c in classes.split(",")]
    if not class_list:
        logger.error("Empty class list provided")
        raise HTTPException(status_code=400, detail="Classes cannot be empty.")

    t0 = time.perf_counter()
    try:
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        original_size = pil_img.size
        processed_img = preprocess_image(pil_img, settings.IMG_SIZE)
    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
    t_preprocess = (time.perf_counter() - t0) * 1000

    try:
        detection_data = detector_service.detect(processed_img, class_list)
    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    t0 = time.perf_counter()
    objects = postprocess_results(detection_data["results"], class_list)
    
    latency = LatencyBreakdown(
        preprocess=t_preprocess + detection_data["timings"]["classes_encoding"],
        backbone=detection_data["timings"]["backbone"],
        prediction=detection_data["timings"]["prediction"],
        total=(time.perf_counter() - t_start) * 1000
    )

    logger.info(f"Detection completed in {latency.total:.2f}ms. Found {len(objects)} objects.")
    return DetectionResponse(
        objects=objects,
        latency=latency,
        image_size=list(original_size)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
