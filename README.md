# Ocean Audio Classifier

A modular Python & Flask web application that classifies ship types (`Tanker`, `Passengership`, `Others`) from underwater/engine `.wav` audio recordings or 13 MFCC acoustic feature vectors.

## Tech Stack
- **Backend:** Python, Flask, REST JSON API (`/api/predict`, `/health`)
- **Audio Processing:** `librosa` (13-coefficient MFCC extraction), `numpy`
- **Machine Learning:** `scikit-learn` (`RandomForestClassifier`, `LabelEncoder`), `pandas`, `joblib`
- **Frontend:** Jinja2 HTML templates & CSS

## Project Structure
```text
├── app.py                  # Flask routes (UI + JSON REST API)
├── utils/
│   ├── audio_utils.py      # WAV loading & 13-MFCC feature extraction/parsing
│   ├── data_utils.py       # CSV persistence & dataset loading
│   └── model_utils.py      # Model loading, inference & retraining
├── templates/              # Jinja2 HTML views (layout, predict, train)
├── static/                 # Stylesheets
├── training_data_mfcc.csv  # Extracted 13-MFCC training dataset
├── rf_ship_classifier.pkl  # Trained Random Forest model
├── label_encoder.pkl       # Class label encoder
└── requirements.txt        # Pinned Python dependencies
```

## Setup & Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000/predict` in your browser.

## Run with Docker
```bash
docker build -t ocean-audio-classifier .
docker run -p 5000:5000 ocean-audio-classifier
```

## API Usage
### Health Check
`GET /health` → `{"status": "ok", "model_ready": true}`

### JSON Prediction
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"mfcc_values": [-400.79, 117.30, -12.46, 22.74, -21.53, 13.03, -0.57, 36.09, -0.79, 16.22, -10.21, 14.62, -0.14]}'
```
