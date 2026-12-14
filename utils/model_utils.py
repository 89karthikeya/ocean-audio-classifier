import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


def load_artifacts(model_path="rf_ship_classifier.pkl", encoder_path="label_encoder.pkl"):
    """Load the serialized Random Forest model and LabelEncoder."""
    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)
    return model, label_encoder


def predict_ship_class(model, label_encoder, mfcc_vector):
    """Run inference on a 1D MFCC vector and return predicted label and confidence map."""
    features = np.asarray(mfcc_vector).reshape(1, -1)
    pred_probs = model.predict_proba(features)[0]
    pred_index = int(np.argmax(pred_probs))
    prediction = label_encoder.inverse_transform([pred_index])[0]
    confidence = {
        str(cls): float(round(prob * 100, 1))
        for cls, prob in zip(label_encoder.classes_, pred_probs)
    }
    return str(prediction), confidence


def retrain_and_save(
    X,
    y,
    model_path="rf_ship_classifier.pkl",
    encoder_path="label_encoder.pkl",
):
    """Retrain the Random Forest classifier and persist updated artifacts."""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y_encoded)

    joblib.dump(model, model_path)
    joblib.dump(label_encoder, encoder_path)
    return len(X)
