"""python -m fcst  — compare models at three forecast origins, plot the latest one."""
import logging
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fcst.data import make_series  # noqa: E402
from fcst.evaluate import holdout  # noqa: E402

import prophet  # noqa: E402,F401  (import first so its logging setup can be overridden below)

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
pd.set_option("display.width", 160)

CUTOFFS = ["2023-09-01", "2024-05-01", "2024-09-01"]


def main() -> None:
    df = make_series()
    allres, last_fc = [], None
    for c in CUTOFFS:
        h = (df.ds >= c).sum()
        res, fcs = holdout(df, c)
        res.insert(0, "cutoff", c)
        print(f"\n== train before {c} ({(df.ds < c).sum()} days), forecast {h} days")
        print(res.drop(columns="cutoff").to_string(index=False))
        allres.append(res)
        last_fc = fcs
    summary = pd.concat(allres).groupby("model", sort=False)[["mae", "mape_%", "coverage_80_%"]].mean().round(1)
    print("\n== mean over the three origins\n" + summary.to_string())

    out = Path("docs")
    out.mkdir(exist_ok=True)
    test = df[df.ds >= CUTOFFS[-1]]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(df.ds[df.ds >= "2024-06-01"], df.y[df.ds >= "2024-06-01"], c="black", lw=1, label="actual")
    for name in ["sarima+fourier+events", "prophet+events", "seasonal_naive"]:
        fc = last_fc[name]
        ax.plot(fc.ds, fc.yhat, lw=1.2, label=name)
    fc = last_fc["sarima+fourier+events"]
    ax.fill_between(fc.ds, fc.lo, fc.hi, alpha=0.15, label="sarima 80% interval")
    ax.axvline(test.ds.iloc[0], ls="--", c="grey")
    ax.set(title="Daily activations: forecasts from 2024-09-01", ylabel="activations")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "forecast.png", dpi=110)
    print(f"\nwrote {out / 'forecast.png'}")


if __name__ == "__main__":
    main()
