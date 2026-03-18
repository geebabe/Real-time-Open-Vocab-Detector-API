# Real-time Open-Vocab Detector API (DART)

A production-ready FastAPI service for real-time, open-vocabulary object detection powered by the **DART (Deformable Anchors for Real-time open-vocab deTection)** framework. 

## 🚀 Key Features

- **Open-Vocabulary Detection**: Define any class at runtime using natural language prompts.
- **Real-Time Performance**: Leverages `Sam3MultiClassPredictorFast` with single-pass inference (backbone runs once, all classes processed simultaneously).
- **Production-Style Architecture**:
    - **Singleton Design**: Model is loaded once on startup and reused for all requests.
    - **Modular Structure**: Seperated into API layer (`main.py`), detector logic (`services/detector.py`), and preprocessing (`services/preprocess.py`).
    - **Detailed Latency Breakdown**: Get insights into Backbone vs. Prediction vs. Preprocessing time.

## 📂 Project Structure

```text
├── app/
│   ├── main.py                # FastAPI entry point & /detect endpoint
│   ├── schemas.py             # Pydantic request/response models
│   ├── core/
│   │   └── config.py          # App configuration (model paths, thresholds)
│   └── services/
│       ├── detector.py        # Core DART wrapper (Singleton)
│       └── preprocess.py      # Image processing & result formatting
├── models/
│   └── dart/                  # DART repository & weights (to be populated)
├── scripts/
│   └── load_test.py           # Testing script for the API
├── requirements.txt           # Project dependencies
└── README.md                  # This file
```

## 🛠️ Setup Instructions

### 1. Clone & Install Dependencies

```bash
# Clone this repository (if not already done)
# Clone DART into the models directory
mkdir -p models/dart
git clone https://github.com/mkturkcan/DART.git models/dart

# Install python dependencies
pip install -r requirements.txt
```

### 2. Download Model Weights
Place your DART/SAM3 weights (e.g., `sam3_b.pt`) in the `models/dart/` directory.

### 3. Configuration
Edit `app/core/config.py` to change the default device, checkpoint path, or image resolution if necessary.

## 🖥️ Running the API

Start the FastAPI server:

```bash
export PYTHONPATH=$PYTHONPATH:.
python app/main.py
```

The API will be available at `http://localhost:8000`. You can access the interactive Swagger documentation at `http://localhost:8000/docs`.

## 🧪 Testing the API

### Using the Test Script

```bash
python scripts/load_test.py "path/to/your/image.jpg" "person, bicycle, dog"
```

### Using cURL

```bash
curl -X POST "http://localhost:8000/detect" \
     -F "image=@test.jpg" \
     -F "classes=person, car, traffic light"
```

---
Built with ❤️ for real-time edge and server-side open-vocab detection.
