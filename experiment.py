"""Последовательная оценка выбранной сети и проверка полноты прогнозов."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from global_model import QuantileGRU, predict
from panel import GROUPS
from probabilistic import (
    adjust_quantiles,
    fit_quantile_adjustment,
    forecast_frame,
    seasonal_naive,
)


def evaluate(model, panel, config):
    validation = []
    for phase, key in [
        ("validation_tune", "validation_tune_start"),
        ("validation_calibrate", "validation_calibrate_start"),
    ]:
        origin = panel.position(config[key])
        validation.append(
            forecast_frame(
                panel,
                origin,
                predict(model, panel, origin, config),
                "GRU",
                phase,
                config,
            )
        )
        validation.append(
            forecast_frame(
                panel,
                origin,
                seasonal_naive(panel, origin, config),
                "SeasonalNaive",
                phase,
                config,
            )
        )
    validation = pd.concat(validation, ignore_index=True)
    calibration = validation.loc[
        validation["model"].eq("GRU") & validation["phase"].eq("validation_calibrate")
    ]
    corrections = fit_quantile_adjustment(calibration)
    records = []
    for date in config["test_origins"]:
        origin = panel.position(date)
        neural = predict(model, panel, origin, config)
        variants = {
            "SeasonalNaive": seasonal_naive(panel, origin, config),
            "GRU": neural,
            "GRU-adjusted": adjust_quantiles(neural, panel, corrections),
        }
        for name, quantiles in variants.items():
            records.append(
                forecast_frame(panel, origin, quantiles, name, "test", config)
            )
    return validation, pd.concat(records, ignore_index=True), corrections


def interval_diagnostics(losses):
    records = []
    for model, all_model in losses.groupby("model"):
        for group in ["All"] + GROUPS:
            rows = (
                all_model
                if group == "All"
                else all_model.loc[all_model["group"].eq(group)]
            )
            positive = rows.loc[rows["actual"].gt(0)]
            records.append(
                {
                    "model": model,
                    "group": group,
                    "zero_actual_fraction": rows["actual"].eq(0).mean(),
                    "zero_width_fraction": rows["width"].le(1e-8).mean(),
                    "positive_observations": len(positive),
                    "positive_day_coverage": positive["covered"].mean(),
                    "below_P10": rows["actual"].lt(rows["P10"]).mean(),
                    "above_P90": rows["actual"].gt(rows["P90"]).mean(),
                    "median_bias": (rows["P50"] - rows["actual"]).mean(),
                }
            )
    return pd.DataFrame(records)


def save_checkpoint(model, selection, config, corrections, path="models/global_gru.pt"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "selection": selection,
            "config": config,
            "quantile_adjustment": corrections,
        },
        path,
    )


def load_checkpoint(path="models/global_gru.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    torch.set_num_threads(checkpoint["config"]["training"]["cpu_threads"])
    model = QuantileGRU(
        checkpoint["selection"]["hidden_size"],
        checkpoint["config"]["training"]["head_size"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def assert_complete(panel, config, forecasts):
    n = len(panel.items)
    expected_rows = n * config["horizon"] * len(config["test_origins"]) * 3
    assert len(forecasts) == expected_rows
    assert set(forecasts["model"]) == {"SeasonalNaive", "GRU", "GRU-adjusted"}
    assert forecasts[["P10", "P50", "P90", "actual"]].notna().all().all()
    assert np.isfinite(forecasts[["P10", "P50", "P90"]].to_numpy()).all()
    assert forecasts["P10"].ge(0).all()
    assert forecasts["P10"].le(forecasts["P50"] + 1e-7).all()
    assert forecasts["P50"].le(forecasts["P90"] + 1e-7).all()
    assert forecasts["origin"].lt(forecasts["date"]).all()
    assert (forecasts["date"] - forecasts["origin"]).dt.days.eq(forecasts["lead"]).all()
    assert not forecasts.duplicated(["model", "StockCode", "origin", "date"]).any()
    assert (
        forecasts.groupby(["model", "StockCode", "origin"])
        .size()
        .eq(config["horizon"])
        .all()
    )
    assert set(forecasts["StockCode"]) == set(panel.items.index)
    assert panel.items["first_sale"].max() <= pd.Timestamp(
        config["cohort"]["latest_first_sale"]
    )
    expected = panel.items["group"].to_dict()
    assert forecasts["group"].equals(forecasts["StockCode"].map(expected))
    baseline = forecasts.loc[forecasts["model"].eq("SeasonalNaive")]
    dates = pd.DatetimeIndex(baseline["date"].unique()).sort_values()
    assert len(dates) == config["horizon"] * len(config["test_origins"])
