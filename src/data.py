"""Download hourly weather for Pakistani cities and build a daily table.

Source: Open-Meteo Historical Weather API (ERA5 reanalysis),
https://open-meteo.com/en/docs/historical-weather-api (CC BY 4.0).
No API key is needed. Raw hourly data is cached in data/.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
API = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2015-01-01", "2024-12-31"

# name: (latitude, longitude, short climate note used in the README)
CITIES = {
    "Karachi":   (24.86, 67.01),
    "Multan":    (30.20, 71.47),
    "Quetta":    (30.18, 66.98),
    "Lahore":    (31.55, 74.34),
    "Islamabad": (33.68, 73.05),
    "Peshawar":  (34.01, 71.58),
}

HOURLY = ["shortwave_radiation", "cloud_cover", "temperature_2m",
          "relative_humidity_2m", "dew_point_2m", "surface_pressure",
          "wind_speed_10m", "precipitation"]


def download_city(name: str, force: bool = False) -> pd.DataFrame:
    path = DATA_DIR / f"{name.lower()}_hourly.csv"
    if path.exists() and not force:
        return pd.read_csv(path, parse_dates=["time"])
    lat, lon = CITIES[name]
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
        "hourly": ",".join(HOURLY), "timezone": "Asia/Karachi",
    })
    print(f"Downloading {name} ...")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=120) as resp:
                payload = json.load(resp)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(10)
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def extraterrestrial_kwh(day_of_year: np.ndarray, lat_deg: float) -> np.ndarray:
    """Daily top-of-atmosphere radiation Ra in kWh/m^2 (FAO-56, eq. 21).

    This is the sunlight that would arrive with no atmosphere at all, so it
    depends only on latitude and date and is known exactly in advance.
    """
    phi = np.radians(lat_deg)
    j = np.asarray(day_of_year, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    delta = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra_mj = (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    return ra_mj / 3.6


def daily_table(name: str) -> pd.DataFrame:
    """One row per day with solar energy, weather summaries and clearness index."""
    h = download_city(name)
    h["date"] = h["time"].dt.normalize()
    sun = h[h["shortwave_radiation"] > 0]
    g = h.groupby("date")
    d = pd.DataFrame({
        # hourly mean W/m^2 summed over 1 h steps -> Wh/m^2 -> kWh/m^2
        "ghi": g["shortwave_radiation"].sum() / 1000,
        "cloud": g["cloud_cover"].mean(),
        "cloud_day": sun.groupby("date")["cloud_cover"].mean(),
        "t_max": g["temperature_2m"].max(),
        "t_min": g["temperature_2m"].min(),
        "rh": g["relative_humidity_2m"].mean(),
        "dew": g["dew_point_2m"].mean(),
        "pressure": g["surface_pressure"].mean(),
        "wind_max": g["wind_speed_10m"].max(),
        "precip": g["precipitation"].sum(),
    })
    d = d[g.size() == 24].copy()  # drop incomplete days
    d.index.name = "date"
    d["ra"] = extraterrestrial_kwh(d.index.dayofyear.values, CITIES[name][0])
    d["kt"] = d["ghi"] / d["ra"]  # clearness index: 0 = dark, ~0.75 = clear sky
    d["city"] = name
    return d.reset_index()


def load_all() -> pd.DataFrame:
    frames = [daily_table(c) for c in CITIES]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = load_all()
    print(df.groupby("city")[["ghi", "kt"]].describe().round(2))
