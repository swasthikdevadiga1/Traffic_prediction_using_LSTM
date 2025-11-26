# Bangalore Traffic Prediction — Minor Project

Project to predict traffic metrics (per junction) for Bangalore using historical dataset, a weather lookup, and a prediction function.

## Overview
- Flask-based web app that serves:
  - A simple frontend (/) and an admin page (/admin).
  - Endpoints to list junctions for a city and to request traffic prediction for a given junction.
- Uses a CSV dataset at `data/Banglore_traffic_Dataset.csv`.
- Calls `src.weather_api.fetch_weather(city, api_key)` to obtain weather and `src.predict.predict_for_junction(...)` to generate predictions.

## Requirements
- Python 3.8+
- Flask
- pandas
- Any additional dependencies used by `src.predict` and `src.weather_api`

Install basics:
```
pip install flask pandas
```

## Environment
- WEATHER_API_KEY — API key required by the weather lookup. The app will return an error if this is not set.

Example (Linux/macOS):
```
export WEATHER_API_KEY="your_api_key_here"
```

## Data
- Default dataset path: `data/Banglore_traffic_Dataset.csv`
- The app expects the dataset to contain a city/area column and a junction/road/intersection column.
- When using the admin add-data form, the following columns are required (this list is taken from the code's `add_data` route):

Required CSV columns:
- Date
- Area Name
- Road/Intersection Name
- Traffic Volume
- Average Speed
- Travel Time Index
- Congestion Level
- Road Capacity Utilization
- Incident Reports
- Environmental Impact
- Public Transport Usage
- Traffic Signal Compliance
- Parking Usage
- Pedestrian and Cyclist Count
- Weather Conditions
- Roadwork and Construction Activity

Notes:
- New rows appended via the admin endpoint will be written to `data/Banglore_traffic_Dataset.csv`. If the file does not exist, a header row will be written first.
- After adding new data you may need to retrain/update your prediction logic in `src.predict` to include the new samples.

## Usage

Run the app:
```
python app.py
```
By default it runs on `http://0.0.0.0:5000` in debug mode.

Frontend:
- `/` — Home page. Shows city selection if dataset loaded.
- `/admin` — Admin page to add new rows via a form.

API endpoints:

- GET /get_junctions?city=<city_name>
  - Returns JSON: { "junctions": [...] }
  - Example:
    ```
    curl "http://localhost:5000/get_junctions?city=Yelahanka"
    ```

- POST /predict
  - Accepts JSON: { "city": "<city>", "junction": "<junction>" }
  - The server fetches weather using WEATHER_API_KEY, then calls prediction function.
  - Example:
    ```
    curl -X POST http://localhost:5000/predict \
      -H "Content-Type: application/json" \
      -d '{"city":"Yelahanka","junction":"Main Rd"}'
    ```
  - Response: { "prediction": <result> }

Error cases:
- If dataset not loaded, /get_junctions returns an error.
- If WEATHER_API_KEY is not set, /predict returns an error.
- If required JSON fields are missing, /predict returns 400.

## Development notes
- Prediction logic is implemented in `src/predict.py`. Weather fetching is implemented in `src/weather_api.py`.
- The app auto-detects columns for city/area and junction/road/intersection by checking column names.
- Keep dataset UTF-8 encoded and CSV formatted with commas.

## Troubleshooting
- If cities list is empty on the homepage, confirm the CSV is present at `data/Banglore_traffic_Dataset.csv` and contains either `Area Name` or `City`.
- For missing junctions, ensure CSV has a column with "road", "junction", or "intersection" in its name.
- Check console logs for printed debug messages about dataset load, weather fetch, and prediction errors.

## License / Contact
- Project created as a minor implementation. Modify and extend as needed.
