"""Synthetic daily device activations for a mobile carrier, 2022-01-01 to 2024-12-31.

Built from parts so each model's strengths and weaknesses can be traced:
  - slow growth with a trend change in mid-2023 (a price change)
  - weekly pattern: weekends are busier
  - yearly pattern: summer dip, December peak
  - events: a new-phone launch every September (10 days of uplift), Black Friday, Christmas Day closures
  - noise proportional to the level
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAUNCHES = ["2022-09-16", "2023-09-22", "2024-09-20"]


def black_fridays(years) -> list[pd.Timestamp]:
    out = []
    for y in years:
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        out.append(nov[nov.weekday == 3][3] + pd.Timedelta(days=1))  # day after 4th Thursday
    return out


def events() -> pd.DataFrame:
    """Event calendar in Prophet's holiday format, also used to build regressors for SARIMA."""
    rows = [{"holiday": "phone_launch", "ds": pd.Timestamp(d), "lower_window": 0, "upper_window": 9}
            for d in LAUNCHES]
    rows += [{"holiday": "black_friday", "ds": d, "lower_window": 0, "upper_window": 3}
             for d in black_fridays(range(2022, 2025))]
    rows += [{"holiday": "christmas", "ds": pd.Timestamp(f"{y}-12-25"), "lower_window": 0, "upper_window": 0}
             for y in range(2022, 2025)]
    return pd.DataFrame(rows)


def make_series(seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    t = np.arange(len(ds))
    change = int(np.argmax(ds >= "2023-07-01"))
    trend = 1000 + 0.35 * t + np.where(t > change, 0.45 * (t - change), 0)
    weekly = np.array([0.92, 0.90, 0.93, 0.97, 1.05, 1.18, 1.05])[ds.weekday]
    doy = ds.dayofyear.to_numpy()
    yearly = 1 + 0.08 * np.cos(2 * np.pi * (doy - 350) / 365.25) - 0.05 * np.exp(-((doy - 200) / 25) ** 2)
    y = trend * weekly * yearly
    for e in events().itertuples():
        days = pd.date_range(e.ds, e.ds + pd.Timedelta(days=e.upper_window))
        mask = ds.isin(days)
        if e.holiday == "phone_launch":
            y[mask] *= 1.0 + 0.9 * np.exp(-np.arange(mask.sum()) / 3)
        elif e.holiday == "black_friday":
            y[mask] *= np.array([1.8, 1.4, 1.3, 1.25])[: mask.sum()]
        else:
            y[mask] *= 0.15
    y *= rng.normal(1, 0.05, len(y))
    return pd.DataFrame({"ds": ds, "y": y.round()})
