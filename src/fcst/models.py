"""Each model takes a training frame (ds, y) and a horizon, and returns ds, yhat, lo, hi (80% interval)."""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from fcst.data import events

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _future(train: pd.DataFrame, h: int) -> pd.DatetimeIndex:
    return pd.date_range(train.ds.iloc[-1] + pd.Timedelta(days=1), periods=h, freq="D")


def seasonal_naive(train: pd.DataFrame, h: int) -> pd.DataFrame:
    """Repeat the last week. Interval from the spread of past week-over-week errors."""
    last = train.y.to_numpy()[-7:]
    yhat = np.resize(last, h)
    err = (train.y - train.y.shift(7)).dropna()
    lo, hi = np.quantile(err, [0.1, 0.9])
    return pd.DataFrame({"ds": _future(train, h), "yhat": yhat, "lo": yhat + lo, "hi": yhat + hi})


def event_dummies(ds: pd.DatetimeIndex) -> pd.DataFrame:
    """One column per event type, with a separate column per day after the event start."""
    cols = {}
    for e in events().itertuples():
        for k in range(e.upper_window + 1):
            name = f"{e.holiday}_d{k}"
            cols.setdefault(name, np.zeros(len(ds)))
            cols[name][ds == e.ds + pd.Timedelta(days=k)] = 1
    return pd.DataFrame(cols, index=ds)


def fourier(ds: pd.DatetimeIndex, period: float = 365.25, k: int = 3) -> pd.DataFrame:
    t = (ds - pd.Timestamp("2022-01-01")).days.to_numpy()
    return pd.DataFrame({f"{f}{i}": fn(2 * np.pi * i * t / period)
                         for i in range(1, k + 1) for f, fn in (("sin", np.sin), ("cos", np.cos))}, index=ds)


def sarima(train: pd.DataFrame, h: int, with_exog: bool = True) -> pd.DataFrame:
    """SARIMA(1,1,1)(1,0,1,7) on log(y). Yearly shape and events enter as regressors when with_exog."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    idx = pd.DatetimeIndex(train.ds)
    fut = _future(train, h)
    exog = exog_f = None
    if with_exog:
        exog = pd.concat([fourier(idx), event_dummies(idx)], axis=1)
        exog_f = pd.concat([fourier(fut), event_dummies(fut)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(np.log(train.y.to_numpy()), exog=exog, order=(1, 1, 1),
                      seasonal_order=(1, 0, 1, 7)).fit(disp=False, maxiter=200)
        fc = res.get_forecast(h, exog=exog_f)
    ci = np.asarray(fc.conf_int(alpha=0.2))
    return pd.DataFrame({"ds": fut, "yhat": np.exp(np.asarray(fc.predicted_mean)), "lo": np.exp(ci[:, 0]),
                         "hi": np.exp(ci[:, 1])})


def prophet(train: pd.DataFrame, h: int, with_holidays: bool = True, yearly="explicit") -> pd.DataFrame:
    """Prophet with multiplicative seasonality.

    yearly="explicit" uses 3 Fourier terms, the same as the SARIMA regressors. Prophet's default ("auto")
    silently turns yearly seasonality off when there are fewer than 730 days of history.
    """
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)  # prophet resets this on first import
    m = Prophet(holidays=events() if with_holidays else None, seasonality_mode="multiplicative",
                interval_width=0.8, yearly_seasonality=3 if yearly == "explicit" else yearly)
    m.fit(train[["ds", "y"]])
    np.random.seed(0)  # interval bounds come from sampling; keep them repeatable
    fc = m.predict(pd.DataFrame({"ds": _future(train, h)}))
    return pd.DataFrame({"ds": fc.ds, "yhat": fc.yhat.to_numpy(), "lo": fc.yhat_lower.to_numpy(),
                         "hi": fc.yhat_upper.to_numpy()})


MODELS = {
    "seasonal_naive": seasonal_naive,
    "sarima": lambda tr, h: sarima(tr, h, with_exog=False),
    "sarima+fourier+events": sarima,
    "prophet (no events)": lambda tr, h: prophet(tr, h, with_holidays=False),
    "prophet+events (yearly=auto)": lambda tr, h: prophet(tr, h, yearly="auto"),
    "prophet+events": prophet,
}
