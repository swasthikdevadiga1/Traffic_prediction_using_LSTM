import os
import requests

OWM_URL = "https://api.openweathermap.org/data/2.5/weather"

def fetch_weather(city_name: str, api_key: str):
    """
    Fetch current weather data from OpenWeatherMap API.
    
    Returns:
        dict: {
            "weather": "Clear" | "Clouds" | "Rain" | ...,
            "temperature": float (°C)
        }
    
    Behavior:
        - Tries fetching weather for the given city.
        - If not found (404), retries with a known parent city like "Bangalore".
        - If API fails or times out, returns default weather ("Clear", 25°C).
    """
    params = {
        "q": city_name,
        "appid": api_key,
        "units": "metric"
    }

    try:
        r = requests.get(OWM_URL, params=params, timeout=10)
        if r.status_code == 404:
            # Retry with 'Bangalore' fallback for sub-areas like "Electronic City"
            print(f"⚠️ City '{city_name}' not found — retrying with 'Bangalore' suffix.")
            params["q"] = f"{city_name}, Bangalore"
            r = requests.get(OWM_URL, params=params, timeout=10)

        r.raise_for_status()  # Raise if any HTTP error
        data = r.json()

        # Extract weather details safely
        main_weather = data.get("weather", [{}])[0].get("main", "Clear")
        temperature = data.get("main", {}).get("temp", 25.0)

        print(f"🌤️ Weather API → {city_name}: {main_weather}, {temperature}°C")
        return {"weather": main_weather, "temperature": temperature}

    except requests.exceptions.RequestException as e:
        print(f"⚠️ Weather API request failed: {e}")
        # Default fallback if API fails
        return {"weather": "Clear", "temperature": 25.0}

