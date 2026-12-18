"""Turn the daily table into a supervised day-ahead forecasting problem.

Each row describes day t and the target is the solar energy of day t+1.
Only information available at the end of day t is used as input, plus two
things that are known in advance from astronomy alone: tomorrow's
top-of-atmosphere radiation (ra_next) and tomorrow's day of year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import CITIES

WEATHER = ["cloud", "cloud_day", "rh", "dew", "t_max", "t_min", "t_range",
           "pressure", "dpressure", "wind_max", "precip"]
HISTORY = ["kt_0", "kt_1", "kt_2", "kt_mean7", "ghi_0"]
CALENDAR = ["ra_next", "doy_sin", "doy_cos", "clim_kt_next"]
CITY_COLS = [f"city_{c}" for c in CITIES]

FEATURE_SETS = {
    "history only": HISTORY + CALENDAR + CITY_COLS,
    "history + weather": HISTORY + WEATHER + CALENDAR + CITY_COLS,
}


def build(daily: pd.DataFrame) -> pd.DataFrame:
    out = []
    for city, d in daily.sort_values("date").groupby("city"):
        d = d.set_index("date").asfreq("D")  # make gaps explicit
        f = pd.DataFrame(index=d.index)
        f["city"] = city
        f["kt_0"] = d["kt"]
        f["kt_1"] = d["kt"].shift(1)
        f["kt_2"] = d["kt"].shift(2)
        f["kt_mean7"] = d["kt"].rolling(7).mean()
        f["ghi_0"] = d["ghi"]
        for col in ["cloud", "cloud_day", "rh", "dew", "t_max", "t_min",
                    "pressure", "wind_max", "precip"]:
            f[col] = d[col]
        f["t_range"] = d["t_max"] - d["t_min"]
        f["dpressure"] = d["pressure"].diff()
        f["ra_next"] = d["ra"].shift(-1)
        doy = (d.index + pd.Timedelta(days=1)).dayofyear
        f["doy_next"] = doy
        f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        f["target_date"] = d.index + pd.Timedelta(days=1)
        f["ghi_next"] = d["ghi"].shift(-1)
        f["kt_next"] = d["kt"].shift(-1)
        out.append(f.dropna())
    df = pd.concat(out).reset_index(drop=True)
    for c in CITIES:
        df[f"city_{c}"] = (df["city"] == c).astype(float)
    return df


def add_climatology(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Average clearness index per city and day of year, from training rows only.

    Smoothed with a 31-day circular window so it is a seasonal curve rather
    than a noisy average of a few years.
    """
    df = df.copy()
    clim = {}
    for city, g in df[train_mask].groupby("city"):
        by_doy = g.groupby("doy_next")["kt_next"].mean().reindex(range(1, 367))
        by_doy = by_doy.interpolate(limit_direction="both")
        padded = pd.concat([by_doy.iloc[-15:], by_doy, by_doy.iloc[:15]])
        smooth = padded.rolling(31, center=True).mean().iloc[15:-15]
        clim[city] = smooth
    df["clim_kt_next"] = [clim[c].loc[d] for c, d in zip(df["city"], df["doy_next"])]
    return df
