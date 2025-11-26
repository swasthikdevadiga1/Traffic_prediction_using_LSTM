"""Preprocessing pipeline:
- load raw CSV
- label encode categorical columns
- scale numeric columns
- build sequences (sliding window) per junction
- save preprocessed CSV + encoders + scalers
"""
import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- Auto-detect project root ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

RAW_CSV = os.path.join(DATA_DIR, "Banglore_traffic_Dataset.csv")
OUT_PREPROCESSED = os.path.join(DATA_DIR, "preprocessed_data.csv")
ENCODERS_PATH = os.path.join(DATA_DIR, "label_encoders.pkl")
SCALERS_PATH = os.path.join(DATA_DIR, "scalers.pkl")

print("📂 Looking for dataset at:", RAW_CSV)

# --- Columns configuration ---
# We'll dynamically detect the weather column name inside load_data()
CATEGORICAL_COLS = ["Area Name", "Road/Intersection Name", "Weather"]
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
    "Temperature"  # we will add this if available
]

DATE_COL = "Date"


def load_data(path=RAW_CSV):
    """Load dataset and normalize column names (handles Weather Conditions variations)."""
    df = pd.read_csv(path, parse_dates=[DATE_COL])
    df.columns = [c.strip() for c in df.columns]  # remove trailing spaces

    # Detect and rename weather column automatically
    weather_col_candidates = ["Weather", "Weather Condition", "Weather Conditions", "Condition"]
    for col in weather_col_candidates:
        if col in df.columns:
            if col != "Weather":
                df.rename(columns={col: "Weather"}, inplace=True)
                print(f"🌦️ Detected weather column '{col}' → renamed to 'Weather'")
            break
    else:
        print("⚠️ No weather column found! Proceeding without it.")
        if "Weather" not in df.columns:
            df["Weather"] = "__NA__"

    # Sort data
    df = df.sort_values(["Area Name", "Road/Intersection Name", DATE_COL])
    df = df.reset_index(drop=True)
    return df


def fit_encoders_and_scalers(df):
    encoders = {}
    scalers = {}

    # ✅ Encode categorical columns
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = df[col].fillna("__NA__")
        le.fit(df[col].astype(str))
        encoders[col] = le
        df[col + "_enc"] = le.transform(df[col].astype(str))

    # ✅ Convert numeric columns from string → float
    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0.0

        # Convert safely
        df[col] = pd.to_numeric(df[col], errors="coerce")

        # Fill missing
        df[col] = df[col].fillna(df[col].median())

    # ✅ Scale numeric columns
    scaler = StandardScaler()
    scaler.fit(df[NUMERIC_COLS])
    scalers['numeric'] = scaler

    df_scaled = scaler.transform(df[NUMERIC_COLS])
    df_scaled = pd.DataFrame(df_scaled, columns=[c + "_s" for c in NUMERIC_COLS])

    df = pd.concat([df, df_scaled], axis=1)
    return df, encoders, scalers



def build_sequences(df, n_timesteps=7):
    """Build sliding window sequences per junction for LSTM training."""
    rows = []
    for (area, junction), group in df.groupby(["Area Name", "Road/Intersection Name"]):
        group = group.sort_values(DATE_COL).reset_index(drop=True)
        if len(group) <= n_timesteps:
            continue
        for i in range(n_timesteps, len(group)):
            window = group.iloc[i - n_timesteps:i]
            target = group.iloc[i]
            row = {
                "Area Name": area,
                "Road/Intersection Name": junction,
                "target_date": target[DATE_COL]
            }
            # store encoded categorical for target record
            row.update({f"{c}_enc": target.get(c + "_enc", 0) for c in CATEGORICAL_COLS})
            # flatten numeric scaled features
            for t_idx in range(n_timesteps):
                trow = window.iloc[t_idx]
                for col in NUMERIC_COLS:
                    row[f"{col}_t{t_idx}"] = trow[col]
                    row[f"{col}_t{t_idx}_s"] = trow.get(col + "_s", trow[col])
                # add weather encoded sequence
                if "Weather_enc" in window.columns:
                    row[f"Weather_t{t_idx}"] = trow["Weather_enc"]
            # targets
            row["Traffic Volume_target"] = target["Traffic Volume"]
            row["Congestion Level_target"] = target["Congestion Level"]
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PREPROCESSED, index=False)
    return out


if __name__ == "__main__":
    print("Loading raw data...")
    df = load_data()
    print(f"✅ Loaded {len(df)} rows.")
    df2, encoders, scalers = fit_encoders_and_scalers(df)
    print("✅ Fitted encoders and scalers.")

    # persist encoders and scalers
    with open(ENCODERS_PATH, "wb") as f:
        pickle.dump(encoders, f)
    with open(SCALERS_PATH, "wb") as f:
        pickle.dump(scalers, f)
    print("✅ Saved encoders and scalers.")

    preproc = build_sequences(df2, n_timesteps=7)
    print(f"✅ Saved preprocessed sequences to {OUT_PREPROCESSED}")

