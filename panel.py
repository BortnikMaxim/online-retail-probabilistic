"""Дневная панель с когортой и группами, зафиксированными по train."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

GROUPS = ["Sparse", "Medium", "Regular"]
GROUP_LABELS = {"Sparse": "Редкие", "Medium": "Умеренные", "Regular": "Регулярные"}


@dataclass
class Panel:
    values: np.ndarray
    dates: pd.DatetimeIndex
    items: pd.DataFrame
    train_stop: int

    def position(self, date):
        return int(self.dates.get_loc(pd.Timestamp(date)))


def prepare_panel(sales, config):
    valid_codes = sales["StockCode"].str.fullmatch(
        config["cohort"]["stock_code_pattern"]
    )
    rows = sales.loc[valid_codes].copy()
    rows["day"] = rows["InvoiceDate"].dt.normalize()
    dates = pd.date_range(
        config["panel_start"], config["panel_end"], freq="D", name="date"
    )
    train = rows.loc[rows["day"].between(dates[0], pd.Timestamp(config["train_end"]))]
    daily = train.groupby(["StockCode", "day"])["Quantity"].sum()
    stats = daily.groupby(level=0).agg(active_days="size", train_units="sum")
    stats["first_sale"] = train.groupby("StockCode")["day"].min()
    stats["observed_train_days"] = (
        pd.Timestamp(config["train_end"]) - stats["first_sale"]
    ).dt.days + 1
    stats["activity"] = stats["active_days"] / stats["observed_train_days"]
    eligible = stats["active_days"].ge(config["cohort"]["min_active_days"]) & stats[
        "first_sale"
    ].le(pd.Timestamp(config["cohort"]["latest_first_sale"]))
    items = stats.loc[eligible].sort_index().copy()
    low, high = config["cohort"]["activity_boundaries"]
    items["group"] = np.select(
        [items["activity"].le(low), items["activity"].le(high)],
        ["Sparse", "Medium"],
        default="Regular",
    )
    items["train_scale"] = np.maximum(
        items["train_units"] / items["observed_train_days"], config["scale_floor"]
    )
    items["description"] = (
        train.groupby("StockCode")["Description"]
        .first()
        .reindex(items.index)
        .fillna("")
        .str.strip()
    )
    items["first_position"] = dates.get_indexer(items["first_sale"])
    selected = rows.loc[rows["StockCode"].isin(items.index) & rows["day"].isin(dates)]
    wide = (
        selected.groupby(["StockCode", "day"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=items.index, columns=dates, fill_value=0)
    )
    values = wide.to_numpy(dtype=np.float32)
    stop = int(dates.get_loc(pd.Timestamp(config["train_end"]))) + 1
    audit = pd.Series(
        {
            "goods_in_train": len(stats),
            "eligible_items": len(items),
            "excluded_items": int((~eligible).sum()),
            "calendar_days": len(dates),
            "train_days": stop,
            "forecast_horizon": config["horizon"],
        },
        name="value",
    )
    if len(items) == 0 or np.any(items["first_position"] < 0):
        raise ValueError("Не удалось сформировать когорту на train.")
    assert np.isfinite(values).all() and (values >= 0).all()
    return Panel(values, dates, items, stop), audit


def choose_examples(panel):
    """Близкий к медиане группы товар с недавними продажами на train."""
    examples = {}
    recent = np.count_nonzero(
        panel.values[:, panel.train_stop - 28 : panel.train_stop], axis=1
    )
    for group in GROUPS:
        items = panel.items.loc[panel.items["group"].eq(group)]
        target_activity = items["activity"].median()
        active = items.loc[recent[panel.items.index.get_indexer(items.index)] >= 1]
        examples[group] = (
            active["activity"]
            .sub(target_activity)
            .abs()
            .sort_values(kind="stable")
            .index[0]
        )
    return examples
