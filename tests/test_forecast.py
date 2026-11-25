import logging

import numpy as np
import pandas as pd

from fcst.data import black_fridays, make_series
from fcst.evaluate import holdout, score
from fcst.models import event_dummies, fourier, prophet, sarima, seasonal_naive

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
DF = make_series()


def test_black_friday_dates():
    assert [d.strftime("%Y-%m-%d") for d in black_fridays([2022, 2023, 2024])] == \
        ["2022-11-25", "2023-11-24", "2024-11-29"]


def test_event_dummies_mark_each_day_after_launch():
    ds = pd.date_range("2024-09-18", "2024-09-23")
    d = event_dummies(ds)
    assert d.loc["2024-09-20", "phone_launch_d0"] == 1
    assert d.loc["2024-09-22", "phone_launch_d2"] == 1
    assert d["phone_launch_d0"].sum() == 1


def test_fourier_terms_are_periodic():
    f = fourier(pd.DatetimeIndex(["2022-03-01", "2023-03-01"]), period=365, k=2)
    assert np.allclose(f.iloc[0], f.iloc[1])


def test_seasonal_naive_repeats_last_week():
    fc = seasonal_naive(DF.iloc[:100], 14)
    assert np.array_equal(fc.yhat.to_numpy()[:7], fc.yhat.to_numpy()[7:])
    assert np.array_equal(fc.yhat.to_numpy()[:7], DF.y.to_numpy()[93:100])


def test_score_coverage():
    actual = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=4), "y": [10, 10, 10, 10]})
    fc = actual.assign(yhat=10.0, lo=[9, 9, 11, 11], hi=[11, 11, 12, 12]).drop(columns="y")
    assert score(actual, fc)["coverage_80_%"] == 50


def test_sarima_with_events_beats_baseline():
    models = {"naive": seasonal_naive, "sarima": sarima}
    res = holdout(DF, "2024-09-01", models)[0].set_index("model")
    assert res.loc["sarima", "mae"] < 0.5 * res.loc["naive", "mae"]


def test_prophet_auto_drops_yearly_under_two_years():
    from prophet import Prophet
    short = DF[DF.ds < "2023-09-01"]
    assert "yearly" not in Prophet().fit(short).seasonalities
    fc = prophet(short, 30)
    assert len(fc) == 30 and fc.yhat.notna().all()
