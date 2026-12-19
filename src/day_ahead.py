"""Day-ahead forecasts with an explicit 24-hour information cutoff."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def features(load):
    if not load.index.is_monotonic_increasing or not (load.index[1:] - load.index[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected consecutive hourly readings in UTC.")
    # For a forecast issued at midnight, even the 23:00 target can use lag 24.
    lagged = load.shift(24)
    data = pd.DataFrame({
        "hour": load.index.hour, "weekday": load.index.day_of_week,
        "month": load.index.month, "last_day_mean": lagged.rolling(24).mean(),
        "last_week_mean": lagged.rolling(168).mean(),
        "weekly_change": lagged - lagged.shift(168),
    }, index=load.index)
    for lag in (24, 25, 48, 72, 168, 336):
        data[f"lag_{lag}"] = load.shift(lag)
    return data


def profile_features(load, x):
    """Learn departures from last week from completed days and aligned weekly ramps."""
    extra = x.copy()
    week = x["lag_168"]
    for hours in (1, 3, 24):
        extra[f"prior_week_ramp_{hours}"] = load.shift(168 - hours) - load.shift(168 + hours)
    extra["prior_week_change"] = week - x["lag_336"]
    extra["daily_change"] = x["lag_24"] - x["lag_48"]
    # At 00:00 UTC the most recent complete day respecting a 24 h embargo is D-2.
    days = load.resample("D").agg(["min", "mean", "max"])
    for stat in days:
        level = days[stat]
        for lag in (2, 7):
            extra[f"{stat}_day_{lag}"] = level.shift(lag).reindex(load.index.normalize()).to_numpy()
        extra[f"{stat}_change"] = (level.shift(2) - level.shift(9)).reindex(load.index.normalize()).to_numpy()
    extra["hour_of_week"] = x["hour"] + 24 * x["weekday"]
    return extra


def paired_predictions(load, x, profile, train, predict):
    def fit(inputs, target):
        regressor = HistGradientBoostingRegressor(
            max_iter=160, learning_rate=.08, l2_regularization=1, early_stopping=False, random_state=42
        )
        regressor.fit(inputs[train], target[train])
        return regressor.predict(inputs[predict])

    direct = fit(x, load)
    deviation = fit(profile, load - x["lag_168"])
    return direct, x.loc[predict, "lag_168"].to_numpy() + deviation


def blend(direct, adjusted, weight):
    return direct * (1 - weight) + adjusted * weight


def select_weight(truth, direct, adjusted):
    errors = [np.mean(np.abs(truth - blend(direct, adjusted, w))) for w in np.linspace(0, 1, 5)]
    return int(np.argmin(errors)) / 4


def evaluate(load):
    if load.empty or load.index[0] != load.index[0].normalize():
        raise ValueError("Begin the hourly series at midnight.")

    x = features(load)
    # Keep complete days together. Do not impute labels or backfill missing loads.
    train_end = len(load) * 8 // 10 // 24 * 24
    test_start = len(load) * 9 // 10 // 24 * 24
    valid = np.isfinite(load) & np.isfinite(x["lag_168"]) & np.isfinite(x["lag_336"])
    position = np.arange(len(load))
    train = valid & (position < train_end)
    calibration = valid & (position >= train_end) & (position < test_start)
    test = valid & (position >= test_start)
    if min(train.sum(), calibration.sum(), test.sum()) < 24:
        raise ValueError("Insufficient valid observations in a chronological split.")

    split = len(load) * 7 // 10 // 24 * 24
    fit = train & (position < split)
    validation = train & ~fit
    if min(fit.sum(), validation.sum()) < 24:
        raise ValueError("Insufficient history to select the mix.")
    profile = profile_features(load, x)
    direct, adjusted = paired_predictions(load, x, profile, fit, validation)
    weight = select_weight(load[validation].to_numpy(), direct, adjusted)

    # Freeze the mix before calibration and testing. Refit on the full training period.
    direct, adjusted = paired_predictions(load, x, profile, train, calibration | test)
    predictions = pd.Series(blend(direct, adjusted, weight), index=load.index[calibration | test])
    residual = (load[calibration] - predictions.loc[load.index[calibration]]).abs()
    width = residual.groupby(residual.index.hour).quantile(.90, interpolation="higher")
    truth = load[test]
    prediction = predictions.loc[truth.index].to_numpy()
    radius = width.reindex(truth.index.hour).fillna(residual.quantile(.90, interpolation="higher")).to_numpy()
    error = np.abs(truth.to_numpy() - prediction)
    weekly = (truth - x.loc[test, "lag_168"]).abs()
    results = {
        "hours": len(truth), "excluded_hours": int(len(load) - test_start - len(truth)),
        "weekly_residual_weight": weight,
        "direct_mae_mw": round(float(np.abs(truth.to_numpy() - direct[calibration.sum():]).mean()), 2),
        "weekly_mae_mw": round(float(weekly.mean()), 2),
        "boosted_mae_mw": round(float(error.mean()), 2),
        "coverage_pct": round(float((error <= radius).mean() * 100), 2),
        "mean_band_width_mw": round(float(radius.mean() * 2), 2),
    }
    replay = pd.DataFrame({"actual": truth, "prediction": prediction,
                           "last_week": x.loc[test, "lag_168"],
                           "lower": prediction - radius, "upper": prediction + radius})
    return results, replay


def main():
    report = {}
    with threadpool_limits(limits=3):
        for code in ("DE", "ES", "FR"):
            df = pd.read_csv(ROOT / f"{code}_cleaned.csv")
            df.index = pd.to_datetime(df.timestamp, utc=True)
            # Insert absent clock ticks as missing values so lags are measured in hours.
            hours = pd.date_range(df.index.min().normalize(), df.index.max(), freq="h", name="timestamp")
            report[code], replay = evaluate(df["load"].reindex(hours))
            replay.to_csv(ROOT / f"{code}_day_ahead.csv", float_format="%.2f")
    content = json.dumps(report, indent=2)
    (ROOT / "day_ahead.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
