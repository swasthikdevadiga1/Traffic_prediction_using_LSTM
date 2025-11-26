from flask import Flask, render_template, request, jsonify
import pandas as pd
import os

# ✅ import prediction function
from src.predict import predict_for_junction

app = Flask(__name__)

# ✅ Load Dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "Banglore_traffic_Dataset.csv")

try:
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"✅ Loaded dataset: {len(df)} rows, columns: {list(df.columns)}")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    df = pd.DataFrame()


# ✅ Home Page
@app.route("/")
def index():
    if df.empty:
        cities = []
    else:
        if "Area Name" in df.columns:
            cities = sorted(df["Area Name"].dropna().unique().tolist())
        elif "City" in df.columns:
            cities = sorted(df["City"].dropna().unique().tolist())
        else:
            print("⚠️ Could not find 'Area Name' or 'City' column.")
            cities = []
    return render_template("index.html", cities=cities)


# ✅ Admin Page
@app.route("/admin")
def admin_page():
    return render_template("admin.html")


@app.route("/add_data", methods=["POST"])
def add_data():
    import csv

    required_cols = [
        "Date", "Area Name", "Road/Intersection Name", "Traffic Volume",
        "Average Speed", "Travel Time Index", "Congestion Level",
        "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
        "Public Transport Usage", "Traffic Signal Compliance", "Parking Usage",
        "Pedestrian and Cyclist Count", "Weather Conditions",
        "Roadwork and Construction Activity"
    ]

    row = []
    for col in required_cols:
        val = request.form.get(col)
        if val is None:
            return f"❌ Missing field: {col}", 400
        row.append(val)

    csv_path = os.path.join("data", "Banglore_traffic_Dataset.csv")

    file_exists = os.path.isfile(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        # write header only when file is new
        if not file_exists:
            writer.writerow(required_cols)

        writer.writerow(row)

    return "✅ Data added successfully! Retrain model to include new data."



# Get Junctions dynamically
@app.route("/get_junctions", methods=["GET"])
def get_junctions():
    city = request.args.get("city")
    if not city:
        return jsonify({"error": "City not provided"}), 400
    if df.empty:
        return jsonify({"error": "Dataset not loaded"}), 500

    # Detect column automatically
    junction_col = None
    for col in df.columns:
        if "junction" in col.lower() or "road" in col.lower() or "intersection" in col.lower():
            junction_col = col
            break

    if not junction_col:
        return jsonify({"error": "Junction column not found"}), 500

    city_col = "Area Name" if "Area Name" in df.columns else "City" if "City" in df.columns else None
    if not city_col:
        return jsonify({"error": "No city column found"}), 500

    city_df = df[df[city_col].astype(str).str.strip().str.lower() == city.strip().lower()]
    junctions = sorted(city_df[junction_col].dropna().unique().tolist())

    print(f"📍 City selected: {city}, found {len(junctions)} junctions (column: {junction_col})")
    return jsonify({"junctions": junctions})


# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "No JSON payload received"}), 400

    city = payload.get("city")
    junction = payload.get("junction")

    if not city or not junction:
        return jsonify({"error": "City and Junction required"}), 400

    # Weather is mandatory
    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key:
        return jsonify({"error": "Weather API key not set"}), 500

    # Fetch weather from API
    try:
        from src.weather_api import fetch_weather
        w = fetch_weather(city, api_key)
        weather_main = w["weather"]
        temperature = w["temperature"]
        print(f"🌤️ Fetched weather for {city}: {weather_main}, {temperature}°C")
    except Exception as e:
        print("❌ Weather API error:", e)
        return jsonify({"error": "Weather API failed: " + str(e)}), 500

    # ✅ Call prediction with mandatory weather
    try:
        res = predict_for_junction(city, junction, weather_main, temperature)
    except Exception as e:
        print("❌ Prediction error:", e)
        return jsonify({"error": str(e)}), 500

    return jsonify({"prediction": res})



# ✅ Run App
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

