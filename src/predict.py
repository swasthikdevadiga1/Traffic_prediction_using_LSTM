"""
Load trained model + encoders + scalers and provide a function `predict_for_junction`
used by Flask app to make real-time predictions.
"""

import os
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# Optional Responsible AI logging
try:
    from .responsible_ai import log_prediction
except ImportError:
    log_prediction = None

# --- File paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PREPROCESSED = os.path.join(BASE_DIR, "data", "preprocessed_data.csv")
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "Banglore_traffic_Dataset.csv")
ENCODERS_PATH = os.path.join(BASE_DIR, "data", "label_encoders.pkl")
SCALERS_PATH = os.path.join(BASE_DIR, "data", "scalers.pkl")

# ✅ Use the final trained model (.keras)
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_lstm_model.keras")

# --- Constants ---
N_TIMESTEPS = 7
NUMERIC_COLS = [
    "Traffic Volume",
    "Average Speed",
    "Travel Time Index",
    "Congestion Level",
    "Road Capacity Utilization",
    "Incident Reports",
    "Environmental Impact",
    "Public Transport Usage",
    "Traffic Signal Compliance",
    "Parking Usage",
    "Pedestrian Count",
    "Roadwork Activity",
    "Temperature",
]

# Globals for caching
_model = None
_encoders = None
_scalers = None


def load_resources():
    """Load model, encoders, and scalers once (cached)."""
    global _model, _encoders, _scalers

    # ✅ Load Model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")

        _model = load_model(MODEL_PATH, compile=False)
        print(f"✅ Loaded LSTM model: {MODEL_PATH}")

    # ✅ Load Encoders
    if _encoders is None:
        if not os.path.exists(ENCODERS_PATH):
            raise FileNotFoundError("❌ Missing encoders.pkl")
        with open(ENCODERS_PATH, "rb") as f:
            _encoders = pickle.load(f)
        print("✅ Encoders loaded.")

    # ✅ Load Scalers
    if _scalers is None:
        if not os.path.exists(SCALERS_PATH):
            raise FileNotFoundError("❌ Missing scalers.pkl")
        with open(SCALERS_PATH, "rb") as f:
            _scalers = pickle.load(f)
        print("✅ Scalers loaded.")

    return _model, _encoders, _scalers   # ✅ FIXED — no __scalers bug


def make_input_sequence(area_name, junction_name, weather_main, temperature):
    """Build last N timestep sequence using weather + temperature."""
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(f"❌ Dataset missing: {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["Date"])

    df_j = df[(df["Area Name"] == area_name) &
              (df["Road/Intersection Name"] == junction_name)]

    if len(df_j) < N_TIMESTEPS:
        raise ValueError("⚠ Not enough data for this junction.")

    df_j = df_j.sort_values("Date").iloc[-N_TIMESTEPS:]

    # Ensure all numeric columns exist
    for col in NUMERIC_COLS:
        if col not in df_j.columns:
            df_j[col] = 0
    df_j = df_j.fillna(method="ffill").fillna(0)

    _, encoders, scalers = load_resources()

    # ✅ Scale numeric features
    scaled_values = scalers["numeric"].transform(df_j[NUMERIC_COLS])

    # ✅ Weather Encoding
    if "Weather" in encoders:
    	weather_encoder = encoders["Weather"]
    	if weather_main not in weather_encoder.classes_:
        # assign index 0 manually instead of trying to transform
        	weather_encoded = 0
    	else:
        	weather_encoded = weather_encoder.transform([weather_main])[0]
    else:
    	weather_encoded = 0


    # ✅ Live Temperature Scaling
    temp_index = NUMERIC_COLS.index("Temperature")
    temp_scaled = scalers["numeric"].transform(
        [[0] * temp_index + [temperature] + [0] * (len(NUMERIC_COLS) - temp_index - 1)]
    )[0][temp_index]

    scaled_values[-1, temp_index] = temp_scaled

    # ✅ Add weather feature
    weather_seq = np.array([weather_encoded] * N_TIMESTEPS).reshape(N_TIMESTEPS, 1)
    X = np.concatenate([scaled_values, weather_seq], axis=1)

    return X.reshape(1, N_TIMESTEPS, X.shape[1])


def predict_for_junction(area_name, junction_name, weather_main, temperature):
    """Predict Traffic Volume & Congestion using LSTM."""
    model, encoders, scalers = load_resources()

    X = make_input_sequence(area_name, junction_name, weather_main, temperature)

    preds = model.predict(X)
    tv_pred, cong_pred = float(preds[0][0]), float(preds[0][1])

    result = {
        "Traffic Volume": tv_pred,
        "Congestion Level": cong_pred,
        "City": area_name,
        "Junction": junction_name,
        "Weather": weather_main,
        "Temperature": temperature
    }

    # Responsible AI logging (optional)
    if log_prediction:
        try:
            log_prediction(area_name, junction_name,
                           {"weather": weather_main, "temperature": temperature},
                           result)
        except Exception as e:
            print("⚠ Logging failed:", e)

    return result


if __name__ == "__main__":
    try:
        print(predict_for_junction("Electronic City", "Hosur Road", "Clear", 25))
    except Exception as e:
        print("❌ Test Error:", e)

