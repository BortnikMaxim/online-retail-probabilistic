"""Вероятностный seasonal-naive, калибровка и оценка квантилей."""

import numpy as np
import pandas as pd

from panel import GROUPS


def seasonal_naive(panel, origin, config):
    """Повторить последнюю неделю и добавить квантили прошлых ошибок."""
    horizon = config["horizon"]
    width = config["baseline_residual_days"]
    q = config["quantiles"]
    previous_week = panel.values[:, origin - 7 : origin]
    prediction = np.empty((len(panel.items), horizon, len(q)), dtype=np.float32)
    first = panel.items["first_position"].to_numpy()
    for block, lag in [(0, 7), (1, 14)]:
        positions = np.arange(max(lag, origin - width), origin)
        residual = panel.values[:, positions] - panel.values[:, positions - lag]
        observed = positions[None, :] - lag >= first[:, None]
        residual = np.where(observed, residual, np.nan)
        corrections = np.nanquantile(residual, q, axis=1).T
        prediction[:, block * 7 : (block + 1) * 7] = (
            previous_week[:, :, None] + corrections[:, None, :]
        )
    return np.maximum(prediction, 0)


def forecast_frame(panel, origin, quantiles, model, phase, config):
    n, h, k = quantiles.shape
    if (n, h, k) != (len(panel.items), config["horizon"], 3):
        raise ValueError("Неверная форма прогнозов.")
    if not np.isfinite(quantiles).all() or np.any(np.diff(quantiles, axis=-1) < -1e-6):
        raise ValueError("Некорректные или пересекающиеся квантили.")
    actual = panel.values[:, origin : origin + h]
    return pd.DataFrame(
        {
            "model": model,
            "phase": phase,
            "origin": panel.dates[origin - 1],
            "StockCode": np.repeat(panel.items.index.to_numpy(), h),
            "group": np.repeat(panel.items["group"].to_numpy(), h),
            "date": np.tile(panel.dates[origin : origin + h].to_numpy(), n),
            "lead": np.tile(np.arange(1, h + 1), n),
            "actual": actual.ravel(),
            "P10": quantiles[:, :, 0].ravel(),
            "P50": quantiles[:, :, 1].ravel(),
            "P90": quantiles[:, :, 2].ravel(),
            "train_scale": np.repeat(panel.items["train_scale"].to_numpy(), h),
        }
    )


def add_losses(frame):
    result = frame.copy()
    result["absolute_error"] = np.abs(result["actual"] - result["P50"])
    for q, column in [(0.1, "P10"), (0.5, "P50"), (0.9, "P90")]:
        residual = result["actual"] - result[column]
        result[f"pinball_{column}"] = np.maximum(q * residual, (q - 1) * residual)
    result["covered"] = (result["actual"] >= result["P10"]) & (
        result["actual"] <= result["P90"]
    )
    result["width"] = result["P90"] - result["P10"]
    result["scaled_pinball"] = (
        result[["pinball_P10", "pinball_P50", "pinball_P90"]].mean(axis=1)
        / result["train_scale"]
    )
    result["interval_score_80"] = (
        result["width"]
        + 10 * np.maximum(result["P10"] - result["actual"], 0)
        + 10 * np.maximum(result["actual"] - result["P90"], 0)
    )
    return result


def summarize(frame, keys):
    return (
        frame.groupby(keys, observed=True)
        .agg(
            n=("actual", "size"),
            MAE_P50=("absolute_error", "mean"),
            pinball_P10=("pinball_P10", "mean"),
            pinball_P50=("pinball_P50", "mean"),
            pinball_P90=("pinball_P90", "mean"),
            coverage=("covered", "mean"),
            mean_width=("width", "mean"),
            scaled_pinball=("scaled_pinball", "mean"),
            interval_score_80=("interval_score_80", "mean"),
        )
        .reset_index()
    )


def fit_quantile_adjustment(frame):
    """Групповые поправки крайних квантилей по отдельному validation-отрезку."""
    corrections = {}
    for group in GROUPS:
        data = frame.loc[frame["group"].eq(group)]
        corrections[group] = {
            "lower": float(
                np.quantile((data["actual"] - data["P10"]) / data["train_scale"], 0.1)
            ),
            "upper": float(
                np.quantile((data["actual"] - data["P90"]) / data["train_scale"], 0.9)
            ),
        }
    return corrections


def adjust_quantiles(prediction, panel, corrections):
    result = prediction.copy()
    for group, correction in corrections.items():
        mask = panel.items["group"].eq(group).to_numpy()
        scale = panel.items.loc[mask, "train_scale"].to_numpy()[:, None]
        result[mask, :, 0] = np.clip(
            prediction[mask, :, 0] + correction["lower"] * scale,
            0,
            prediction[mask, :, 1],
        )
        result[mask, :, 2] = np.maximum(
            prediction[mask, :, 2] + correction["upper"] * scale,
            prediction[mask, :, 1],
        )
    return result
