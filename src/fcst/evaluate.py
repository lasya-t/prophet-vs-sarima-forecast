from __future__ import annotations

import time

import numpy as np
import pandas as pd

from fcst.data import events
from fcst.models import MODELS


def event_days(ds: pd.Series) -> np.ndarray:
    days = set()
    for e in events().itertuples():
        days |= set(pd.date_range(e.ds, e.ds + pd.Timedelta(days=e.upper_window)))
    return ds.isin(days).to_numpy()


def score(actual: pd.DataFrame, fc: pd.DataFrame) -> dict:
    m = actual.merge(fc, on="ds")
    err = (m.y - m.yhat).abs()
    ev = event_days(m.ds)
    return {"mae": err.mean(), "mape_%": 100 * (err / m.y).mean(),
            "mae_event_days": err[ev].mean(), "mae_normal_days": err[~ev].mean(),
            "coverage_80_%": 100 * ((m.y >= m.lo) & (m.y <= m.hi)).mean()}


def holdout(df: pd.DataFrame, cutoff: str = "2024-09-01", models=None) -> tuple[pd.DataFrame, dict]:
    train, test = df[df.ds < cutoff], df[df.ds >= cutoff]
    rows, forecasts = [], {}
    for name, fn in (models or MODELS).items():
        t = time.perf_counter()
        fc = fn(train, len(test))
        forecasts[name] = fc
        rows.append({"model": name, **score(test, fc), "fit_s": time.perf_counter() - t})
    return pd.DataFrame(rows).round(1), forecasts
