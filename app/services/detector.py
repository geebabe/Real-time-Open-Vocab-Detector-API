import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add DART to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DART_PATH = BASE_DIR / "models" / "dart" / "DART"
if str(DART_PATH) not in sys.path:
    sys.path.append(str(DART_PATH))

from sam3.model_builder import build_sam3_image_model, load_pruned_config, build_pruned_sam3_image_model
from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast
from app.core.config import settings

class DetectorService:
    _instance = None
    _predictor = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DetectorService, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        logger.info(f"Initializing DART model on {settings.DEVICE}...")
        
        checkpoint_path = Path(settings.CHECKPOINT_PATH)
        if not checkpoint_path.is_absolute():
            checkpoint_path = BASE_DIR / checkpoint_path

        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint not found at {checkpoint_path}. Ensure weights are downloaded.")
            # Fallback or error handling
        
        pruned_config = load_pruned_config(str(checkpoint_path)) if checkpoint_path.exists() else None
        
        if pruned_config is not None:
            self.model = build_pruned_sam3_image_model(
                checkpoint_path=str(checkpoint_path),
                pruning_config=pruned_config,
                device=settings.DEVICE,
                eval_mode=True
            )
        else:
            self.model = build_sam3_image_model(
                device=settings.DEVICE,
                checkpoint_path=str(checkpoint_path) if checkpoint_path.exists() else None,
                eval_mode=True
            )

        if settings.IMG_SIZE != 1008:
            self.model.backbone.vision_backbone.position_encoding.precompute_for_resolution(settings.IMG_SIZE)

        self._predictor = Sam3MultiClassPredictorFast(
            self.model,
            device=settings.DEVICE,
            resolution=settings.IMG_SIZE,
            use_fp16=True,
            single_pass=settings.SINGLE_PASS,
            detection_only=True
        )
        logger.info("DART Model initialized successfully.")

    def detect(self, image: Image.Image, classes: List[str]) -> Dict[str, Any]:
        """
        Run detection pipeline: set_classes -> set_image -> predict.
        """
        timings = {}
        
        # 1. Set Classes (Text Encoding)
        t0 = time.perf_counter()
        self._predictor.set_classes(classes)
        timings["classes_encoding"] = (time.perf_counter() - t0) * 1000

        # 2. Backbone Pass
        t0 = time.perf_counter()
        state = self._predictor.set_image(image)
        if settings.DEVICE == "cuda":
            torch.cuda.synchronize()
        timings["backbone"] = (time.perf_counter() - t0) * 1000

        # 3. Prediction Pass (Encoder-Decoder + Global Scoring)
        t0 = time.perf_counter()
        results = self._predictor.predict(
            state,
            confidence_threshold=settings.CONF_THRESHOLD,
            nms_threshold=settings.NMS_THRESHOLD
        )
        if settings.DEVICE == "cuda":
            torch.cuda.synchronize()
        timings["prediction"] = (time.perf_counter() - t0) * 1000
        
        timings["total"] = timings["backbone"] + timings["prediction"]
        
        return {
            "results": results,
            "timings": timings
        }

# Global instance for singleton behavior
detector_service = DetectorService()
