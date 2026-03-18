import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Real-time Open-Vocab Detector API"
    DEVICE: str = "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu"
    CHECKPOINT_PATH: str = "models/dart/DART/sam3_b.pt" # Default
    IMG_SIZE: int = 1008
    CONF_THRESHOLD: float = 0.3
    NMS_THRESHOLD: float = 0.7
    FAST_MODE: bool = True
    SINGLE_PASS: bool = True

    class Config:
        env_file = ".env"

settings = Settings()
