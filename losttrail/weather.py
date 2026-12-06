"""Optional current conditions from Open-Meteo (https://open-meteo.com, free for non-commercial use, CC BY 4.0).

Only the region's coordinates are sent. The WMO weather code and visibility are mapped to the four documented model
conditions (clear / rain / fog / snow); temperature and wind are shown for context and have no model effect. Without
internet the app falls back to the user's own choice.
"""
import json
import urllib.parse
import urllib.request
from datetime import datetime

API = "https://api.open-meteo.com/v1/forecast"
FOG_VISIBILITY_M = 1000      # visibility below this counts as fog (WMO fog definition)
WMO_TEXT = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "depositing rime fog",
            51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
            61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
            71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers", 81: "rain showers",
            82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
            96: "thunderstorm with hail", 99: "thunderstorm with hail"}


def condition_from(code, visibility_m=None):
    """Map a WMO weather code (and visibility) to the model's four conditions."""
    code = int(code)
    if code in (71, 73, 75, 77, 85, 86):
        return "snow"
    if code in (45, 48) or (visibility_m is not None and visibility_m < FOG_VISIBILITY_M):
        return "fog"
    if 51 <= code <= 67 or 80 <= code <= 82 or code >= 95:
        return "rain"
    return "clear"


def fetch_current(lat, lon, elevation_m=None, timeout=6.0):
    """Current conditions at a point. Raises on network errors (the caller shows a fallback message)."""
    q = {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "timezone": "Asia/Kolkata",
         "current": "temperature_2m,precipitation,weather_code,visibility,wind_speed_10m,cloud_cover"}
    if elevation_m is not None:
        q["elevation"] = f"{elevation_m:.0f}"       # Open-Meteo adjusts temperature to this elevation
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers={"User-Agent": "LostTrail-academic-prototype/0.3"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    cur = data["current"]
    vis = cur.get("visibility")
    return {"condition": condition_from(cur["weather_code"], vis), "code": int(cur["weather_code"]),
            "text": WMO_TEXT.get(int(cur["weather_code"]), f"WMO code {cur['weather_code']}"),
            "temperature_c": cur.get("temperature_2m"), "precipitation_mm": cur.get("precipitation"),
            "visibility_m": vis, "wind_kmh": cur.get("wind_speed_10m"), "cloud_cover": cur.get("cloud_cover"),
            "time": cur.get("time"), "elevation_m": data.get("elevation"),
            "retrieved": datetime.now().strftime("%Y-%m-%d %H:%M"), "source": "Open-Meteo (CC BY 4.0)"}
