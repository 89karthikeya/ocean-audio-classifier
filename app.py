import os
from flask import Flask, jsonify, render_template, request

from utils.audio_utils import extract_mfcc_from_wav, parse_mfcc_string
from utils.data_utils import append_csv_row, load_training_data
from utils.model_utils import load_artifacts, predict_ship_class, retrain_and_save

app = Flask(__name__)

UPLOAD_DIR = "data/uploads"
TRAINING_CSV = "training_data_mfcc.csv"
PREDICTED_CSV = "predicted_mfccs.csv"
MODEL_PATH = "rf_ship_classifier.pkl"
ENCODER_PATH = "label_encoder.pkl"

os.makedirs(UPLOAD_DIR, exist_ok=True)


def _extract_input_features(req):
    """Extract a 13-element MFCC vector from either an uploaded WAV file or form text."""
    wav_file = req.files.get("wav_file")
    mfcc_values = req.form.get("mfcc_values", "").strip()

    if wav_file and wav_file.filename:
        save_path = os.path.join(UPLOAD_DIR, os.path.basename(wav_file.filename))
        wav_file.save(save_path)
        return extract_mfcc_from_wav(save_path, n_mfcc=13)

    if mfcc_values:
        return parse_mfcc_string(mfcc_values, expected_len=13)

    raise ValueError("Please upload a WAV file or enter 13 MFCC values.")


@app.route("/")
def home():
    return render_template("layout.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_ready": os.path.exists(MODEL_PATH)}), 200


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    confidence_scores = None
    error = None

    if request.method == "POST":
        try:
            mfcc_mean = _extract_input_features(request)
            model, label_encoder = load_artifacts(MODEL_PATH, ENCODER_PATH)
            prediction, confidence_scores = predict_ship_class(
                model, label_encoder, mfcc_mean
            )
            append_csv_row(PREDICTED_CSV, list(mfcc_mean.flatten()) + [prediction])
        except Exception as e:
            error = str(e)

    return render_template(
        "predict.html",
        prediction=prediction,
        confidence=confidence_scores,
        error=error,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON REST API endpoint for ship classification."""
    try:
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            raw = payload.get("mfcc_values")
            if isinstance(raw, list):
                if len(raw) != 13:
                    raise ValueError("mfcc_values list must contain exactly 13 numbers.")
                mfcc_mean = [float(v) for v in raw]
            elif isinstance(raw, str):
                mfcc_mean = parse_mfcc_string(raw, expected_len=13)
            else:
                raise ValueError("Provide 'mfcc_values' as a 13-item list or comma-separated string.")
        else:
            mfcc_mean = _extract_input_features(request)

        model, label_encoder = load_artifacts(MODEL_PATH, ENCODER_PATH)
        prediction, confidence_scores = predict_ship_class(
            model, label_encoder, mfcc_mean
        )
        return jsonify({"prediction": prediction, "confidence": confidence_scores}), 200
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/train", methods=["GET", "POST"])
def train():
    message = None
    error = None

    if request.method == "POST":
        label = request.form.get("label", "").strip()
        try:
            if not label:
                raise ValueError("Please enter a label (e.g., Tanker, Passengership, Others).")

            mfcc_mean = _extract_input_features(request)
            append_csv_row(TRAINING_CSV, list(mfcc_mean.flatten()) + [label])

            X, y = load_training_data(TRAINING_CSV)
            sample_count = retrain_and_save(X, y, MODEL_PATH, ENCODER_PATH)
            message = f"Model retrained on {sample_count} samples."
        except Exception as e:
            error = str(e)

    return render_template("train.html", message=message, error=error)


if __name__ == "__main__":
    app.run(debug=True)
