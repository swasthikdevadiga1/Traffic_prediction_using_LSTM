"""
Final stable LSTM training script (TensorFlow 2.13 compatible)
"""

import os
import math
import numpy as np
import pandas as pd
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "preprocessed_data.csv")

MODEL_FINAL_PATH = os.path.join(BASE_DIR, "models", "traffic_lstm_model.keras")
MODEL_CKPT_H5 = os.path.join(BASE_DIR, "models", "tmp_checkpoint.h5")  # ✅ fallback H5 format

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


def load_sequences(path=DATA_PATH):
    """Load preprocessed data"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found!")

    try:
        df = pd.read_csv(path, parse_dates=["target_date"])
        print("✅ Parsed target_date as datetime.")
    except:
        df = pd.read_csv(path)

    df.columns = [c.strip() for c in df.columns]
    print(f"📊 Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def make_X_y(df):
    """Build sequences for model training"""
    seq_cols = []
    for t in range(N_TIMESTEPS):
        for col in NUMERIC_COLS:
            scaled = f"{col}_t{t}_s"
            raw = f"{col}_t{t}"
            seq_cols.append(scaled if scaled in df.columns else raw)

    X_num = df[seq_cols].values

    weather_cols = [f"Weather_t{t}" for t in range(N_TIMESTEPS) if f"Weather_t{t}" in df.columns]
    if weather_cols:
        X_weather = df[weather_cols].values
        X = np.concatenate([X_num, X_weather], axis=1)
    else:
        X = X_num

    n_features = X.shape[1] // N_TIMESTEPS
    X = X.reshape(-1, N_TIMESTEPS, n_features)

    y = df[["Traffic Volume_target", "Congestion Level_target"]].values

    return X, y


def build_model(timesteps, features):
    """Define LSTM architecture"""
    inp = Input(shape=(timesteps, features))
    x = LSTM(128, return_sequences=True)(inp)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    x = LSTM(64)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    x = Dense(32, activation="relu")(x)
    out = Dense(2, activation="linear")(x)

    model = Model(inp, out)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


if __name__ == "__main__":
    print("🚀 Starting LSTM training...")

    df = load_sequences()
    X, y = make_X_y(df)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.25, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    print(f"📘 Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    model = build_model(X.shape[1], X.shape[2])
    model.summary()

    # ✅ Use .h5 checkpoint (fully supported)
    ckpt = ModelCheckpoint(
        MODEL_CKPT_H5,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
            ckpt
        ],
        verbose=1
    )

    print("✅ Training complete. Loading best checkpoint...")
    best_model = load_model(MODEL_CKPT_H5)   # ✅ FIXED: correct loading

    print("✅ Saving final model in native .keras format...")
    best_model.save(MODEL_FINAL_PATH)

    preds = best_model.predict(X_test)

    mae_tv = mean_absolute_error(y_test[:, 0], preds[:, 0])
    mae_cong = mean_absolute_error(y_test[:, 1], preds[:, 1])
    rmse_tv = math.sqrt(mean_squared_error(y_test[:, 0], preds[:, 0]))
    rmse_cong = math.sqrt(mean_squared_error(y_test[:, 1], preds[:, 1]))

    print("\n📈 Test Performance:")
    print(f"MAE Traffic Volume: {mae_tv:.3f}")
    print(f"MAE Congestion: {mae_cong:.3f}")
    print(f"RMSE Traffic Volume: {rmse_tv:.3f}")
    print(f"RMSE Congestion: {rmse_cong:.3f}")

    print(f"✅ Final model saved at: {MODEL_FINAL_PATH}")
    print("🎉 Training completed successfully!")

