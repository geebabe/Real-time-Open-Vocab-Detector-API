from typing import List, Dict, Optional
from pydantic import BaseModel, Field

class DetectionBox(BaseModel):
    label: str
    score: float
    bbox: List[float] = Field(..., description="[x1, y1, x2, y2]")

class LatencyBreakdown(BaseModel):
    preprocess: float
    backbone: float
    prediction: float
    total: float

class DetectionResponse(BaseModel):
    objects: List[DetectionBox]
    latency: LatencyBreakdown
    image_size: List[int]

class DetectionRequest(BaseModel):
    classes: str = Field(..., description="Comma-separated list of classes (e.g., 'person, car, dog')")
