# prophet-vs-sarima-forecast

Compares Prophet and SARIMA on three years of daily device activations for a mobile carrier. The series has a
trend change, weekly and yearly seasonality, and one-off events (new-phone launches, Black Friday, Christmas
closures). Each model is scored on accuracy, on event days vs normal days, and on whether its 80% prediction
interval actually holds 80% of outcomes.

![forecasts from 2024-09-01](docs/forecast.png)

## Data

Synthetic daily activations from 2022-01-01 to 2024-12-31 (1,096 days, about 1,000–3,000 per day). The data
is built from known parts:

- a growth trend whose slope increases from July 2023
- a weekly pattern (Saturday is busiest)
- a yearly pattern (summer dip, December peak)
- a phone launch every September (10 days of uplift), Black Friday (4 days) and Christmas Day closures
- 5% multiplicative noise

The same event calendar is given to both model families: Prophet gets it as holidays, SARIMA as dummy
regressors.

## Models

| Model | Setup |
|---|---|
| seasonal_naive | repeat the last week |
| sarima | SARIMA(1,1,1)(1,0,1,7) on log(y) |
| sarima+fourier+events | the same, plus 3 yearly Fourier pairs and per-day event dummies as regressors |
| prophet (no events) | multiplicative seasonality, yearly order 3 |
| prophet+events (yearly=auto) | Prophet defaults for yearly seasonality |
| prophet+events | holidays + yearly order 3 |

## Results (`PYTHONPATH=src python -m fcst`)

Each origin forecasts from its cutoff to the end of 2024 (488, 245 and 122 days).

| Model | MAE 2023-09 | MAE 2024-05 | MAE 2024-09 | Mean MAPE | Mean 80% coverage |
|---|---|---|---|---|---|
| seasonal_naive | 278.1 | 217.8 | 253.3 | 16.6% | 33% |
| sarima | 238.5 | 171.1 | 239.7 | 14.7% | 92% |
| sarima+fourier+events | 119.6 | 65.4 | 76.1 | 5.5% | 68% |
| prophet (no events) | 164.2 | 99.1 | 143.7 | 10.4% | 72% |
| prophet+events (yearly=auto) | 285.2 | 64.2 | 75.2 | 9.2% | 59% |
| **prophet+events** | **95.8** | **63.8** | **74.6** | **5.0%** | 58% |

- **Telling the model about events matters more than which library you use.** With the same calendar,
  Prophet and SARIMA end up close (MAE 74.6 vs 76.1 from 2024-09). Without it, both fall apart on launch and
  Black Friday days: from 2024-09 the event-day MAE is 563 (Prophet) and 716 (SARIMA), against 111 and 110
  with events.
- **Leaving events out also hurts normal days.** Prophet without events has a normal-day MAE of 84.9 vs 69.5,
  because the spikes pull its trend and seasonality fit off.
- **Prophet's intervals are too narrow.** With events, its "80%" intervals contained 39–69% of actual values. SARIMA with
  regressors came close to the target at the two later origins (80.4%, 79.5%) but not at the first (45.3%).
  Plain SARIMA reaches 92%, but only because its intervals are very wide.
- **Speed.** Prophet fits in about 0.2 s here. SARIMA with 30+ regressors takes about 5–6 s.

## The 2023-09 surprise

At the first origin, Prophet with events scored MAE 285, worse than seasonal naive. I first suspected the trend
changepoints: by default they only go in the first 80% of history, which ends in May 2023, while the slope
change happens in July. Setting `changepoint_range=0.95` moved the last changepoint to July 31 but only
improved MAE from 285.2 to 282.5, so that wasn't it.

The forecast errors grew steadily toward winter, which pointed at seasonality instead. With 608 days of
history (less than 730), Prophet's default `yearly_seasonality="auto"` **turns yearly seasonality off**, and it
doesn't warn you. Setting it explicitly (order 3, matching the SARIMA Fourier terms) brings MAE down to 95.8.
The repo keeps the `auto` variant in the comparison so the pitfall stays visible, and a test checks it.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m fcst     # about 30 s, writes docs/forecast.png
pytest -q
```
