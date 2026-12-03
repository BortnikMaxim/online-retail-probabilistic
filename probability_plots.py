"""Графики панели и вероятностных прогнозов."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from panel import GROUPS, GROUP_LABELS, choose_examples

MODELS = ["SeasonalNaive", "GRU", "GRU-adjusted"]
MODEL_LABELS = {
    "SeasonalNaive": "Seasonal naive",
    "GRU": "GRU",
    "GRU-adjusted": "GRU + поправка",
}
COLORS = {"SeasonalNaive": "#3265A0", "GRU": "#147C75", "GRU-adjusted": "#B46532"}
INK = "#203343"


def set_style():
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.dpi": 105,
            "figure.facecolor": "white",
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#BDC9D3",
            "axes.labelcolor": "#526779",
            "grid.color": "#E5ECF2",
            "grid.linewidth": 0.7,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 9,
        },
    )


def plot_panel_profile(panel):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    fig.suptitle("Различия товаров по train", x=0.05, ha="left", weight="bold")
    colors = ["#B7C9DA", "#62A69F", "#2B668F"]
    for group, color in zip(GROUPS, colors):
        values = panel.items.loc[panel.items["group"].eq(group), "activity"]
        axes[0].hist(
            values,
            bins=np.linspace(0, 1, 31),
            color=color,
            label=f"{GROUP_LABELS[group]} · {len(values)} товаров",
            alpha=0.85,
        )
    for bound in [0.1, 0.4]:
        axes[0].axvline(bound, color=INK, ls="--", lw=0.9)
    axes[0].set(
        title="Доля дней с положительными продажами",
        xlabel="Активность после первой продажи",
        ylabel="Количество товаров",
    )
    axes[0].legend(loc="upper right", fontsize=8)
    data = panel.items.assign(
        mean_quantity=panel.items["train_units"] / panel.items["observed_train_days"]
    ).copy()
    data["log_mean"] = np.log1p(data["mean_quantity"])
    sns.boxplot(
        data=data,
        x="group",
        y="log_mean",
        order=GROUPS,
        color="#93BDBB",
        width=0.55,
        fliersize=1.7,
        linewidth=1.1,
        ax=axes[1],
    )
    ticks = np.array([0, 1, 3, 10, 30, 100, 300])
    axes[1].set_yticks(np.log1p(ticks), ticks)
    axes[1].set_xticks(range(3), [GROUP_LABELS[g] for g in GROUPS])
    axes[1].set(
        title="Масштаб средних дневных объёмов",
        xlabel="Группа по train",
        ylabel="Среднее, шт. в день · шкала log1p",
    )
    return fig


def plot_train_examples(panel):
    examples = choose_examples(panel)
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.1), sharex=True, layout="constrained")
    for ax, group in zip(axes, GROUPS):
        code = examples[group]
        i = panel.items.index.get_loc(code)
        values = pd.Series(
            panel.values[i, : panel.train_stop], index=panel.dates[: panel.train_stop]
        )
        values = values.where(values.index >= panel.items.loc[code, "first_sale"])
        ax.plot(values.index, values, color="#7C8F9F", lw=0.9, label="Продажи")
        ax.plot(
            values.index,
            values.rolling(7, min_periods=1).mean(),
            color="#147C75",
            lw=1.7,
            label="Среднее за 7 дней",
        )
        ax.set(
            title=f"{GROUP_LABELS[group]} · {code} · {panel.items.loc[code, 'description']}",
            ylabel="Продано, шт.",
            ylim=(0, None),
        )
    axes[0].legend(loc="upper left")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    axes[-1].set_xlabel("Дневной календарь train")
    return fig


def plot_split(panel, config):
    fig, ax = plt.subplots(figsize=(12, 3.25), layout="constrained")
    stages = [
        ("Train", config["panel_start"], config["train_end"], "#C4D2E0"),
        (
            "Validation · выбор модели",
            config["validation_tune_start"],
            "2011-09-14",
            "#74AAA3",
        ),
        (
            "Validation · поправки",
            config["validation_calibrate_start"],
            "2011-09-28",
            "#C6A16D",
        ),
    ]
    for y, (label, start, end, color) in enumerate(stages):
        first = pd.Timestamp(start)
        count = (pd.Timestamp(end) - first).days + 1
        ax.broken_barh([(mdates.date2num(first), count)], (y - 0.26, 0.52), color=color)
        ax.text(
            mdates.date2num(first) + count / 2,
            y,
            f"{count} д.",
            ha="center",
            va="center",
            fontsize=9,
        )
    for start in config["test_origins"]:
        ax.broken_barh(
            [(mdates.date2num(pd.Timestamp(start)), config["horizon"])],
            (3 - 0.26, 0.52),
            facecolor="#D5AAA2",
            edgecolor="white",
            linewidth=1.5,
        )
    ax.set_yticks(
        [0, 1, 2, 3], [s[0] for s in stages] + ["Test · 4 прогноза по 14 дней"]
    )
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    ax.set(
        title="Временные границы и rolling-origin evaluation", xlabel="Календарная дата"
    )
    ax.grid(axis="x", visible=False)
    return fig


def plot_learning(curves, candidates, baseline_score):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.15), layout="constrained")
    for hidden, color in [(32, "#147C75"), (64, "#3265A0")]:
        data = curves.loc[curves["hidden_size"].eq(hidden)]
        axes[0].plot(
            data["epoch"],
            data["train_pinball_normalized"],
            color=color,
            lw=1.7,
            marker="o",
            ms=3,
            label=f"GRU {hidden}",
        )
        axes[1].plot(
            data["epoch"],
            data["validation_scaled_pinball"],
            color=color,
            lw=1.7,
            marker="o",
            ms=3,
            label=f"GRU {hidden}",
        )
        selected = candidates.loc[candidates["hidden_size"].eq(hidden)].iloc[0]
        axes[1].scatter(
            selected["best_epoch"],
            selected["validation_score"],
            marker="D",
            s=55,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
    axes[1].axhline(
        baseline_score, color="#9D724F", ls="--", lw=1.1, label="Seasonal naive"
    )
    axes[0].set(
        title="Обучающая функция потерь",
        xlabel="Эпоха",
        ylabel="Pinball / масштаб контекста",
    )
    axes[1].set(
        title="Выбор по первой половине validation",
        xlabel="Эпоха",
        ylabel="Pinball / масштаб train",
    )
    axes[0].legend()
    axes[1].legend()
    return fig


def plot_examples(panel, forecasts, config):
    origin = pd.Timestamp(config["test_origins"][-1]) - pd.Timedelta(days=1)
    examples = choose_examples(panel)
    fig, axes = plt.subplots(
        3, 2, figsize=(12, 8.5), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle(
        "Последний тестовый прогноз · 10–23 ноября", x=0.05, ha="left", weight="bold"
    )
    first = panel.position(config["test_origins"][-1])
    for row, group in enumerate(GROUPS):
        code = examples[group]
        item = panel.items.index.get_loc(code)
        history_dates = panel.dates[first - 28 : first]
        history = panel.values[item, first - 28 : first]
        for col, model in enumerate(["SeasonalNaive", "GRU"]):
            ax = axes[row, col]
            path = forecasts.loc[
                forecasts["origin"].eq(origin)
                & forecasts["StockCode"].eq(code)
                & forecasts["model"].eq(model)
            ].sort_values("date")
            ax.axvspan(path["date"].min(), path["date"].max(), color="#EDF2F5")
            ax.axvline(origin, color="#A1B2BF", ls="--", lw=0.8)
            ax.plot(history_dates, history, color="#8F9FAA", lw=1, label="История")
            ax.fill_between(
                path["date"],
                path["P10"],
                path["P90"],
                color="#3265A0",
                alpha=0.18,
                label="P10–P90",
            )
            ax.plot(path["date"], path["P50"], color="#147C75", lw=1.8, label="P50")
            ax.plot(
                path["date"],
                path["actual"],
                color=INK,
                marker="o",
                ms=3,
                lw=1.15,
                label="Факт",
            )
            ax.set(
                title=f"{GROUP_LABELS[group]} · {code} · {MODEL_LABELS[model]}",
                ylabel="Продано, шт.",
                ylim=(0, None),
            )
            ax.grid(axis="x", visible=False)
            ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))
    axes[0, 0].legend(loc="upper left", ncols=2, fontsize=8)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(
            mdates.WeekdayLocator(byweekday=mdates.MO, interval=2)
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.set_xlabel("Дата")
    return fig


def comparison_table(overall, groups):
    return pd.concat([overall.assign(group="All"), groups], ignore_index=True)


def plot_group_errors(overall, groups):
    table = comparison_table(overall, groups)
    columns = ["All"] + GROUPS
    labels = ["Все"] + [GROUP_LABELS[g] for g in GROUPS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    for ax, metric, title, unit in [
        (axes[0], "MAE_P50", "Ошибка медианного прогноза", "MAE, шт."),
        (
            axes[1],
            "scaled_pinball",
            "Pinball с учётом масштаба товаров",
            "Средний scaled pinball",
        ),
    ]:
        values = table.pivot(index="model", columns="group", values=metric).reindex(
            index=MODELS, columns=columns
        )
        sns.heatmap(
            values,
            annot=True,
            fmt=".2f" if metric == "MAE_P50" else ".3f",
            cmap="YlGnBu",
            linewidths=0.9,
            linecolor="white",
            ax=ax,
            cbar_kws={"label": unit, "pad": 0.02},
        )
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS], rotation=0)
        ax.set(title=title, xlabel="Группа по train", ylabel="")
    return fig


def plot_intervals(overall, groups):
    table = comparison_table(overall, groups)
    names = ["All"] + GROUPS
    labels = ["Все"] + [GROUP_LABELS[g] for g in GROUPS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    x = np.arange(4)
    for i, model in enumerate(MODELS):
        subset = table.loc[table["model"].eq(model)].set_index("group").reindex(names)
        for ax, metric, factor in [
            (axes[0], "coverage", 100),
            (axes[1], "mean_width", 1),
        ]:
            ax.bar(
                x + (i - 1) * 0.23,
                subset[metric] * factor,
                width=0.23,
                color=COLORS[model],
                label=MODEL_LABELS[model],
            )
    axes[0].axhline(80, color=INK, ls="--", lw=1, label="Номинальные 80%")
    axes[0].set(title="Покрытие P10–P90", ylabel="Доля попаданий, %", ylim=(0, 103))
    axes[1].set(title="Средняя ширина P10–P90", ylabel="Ширина, шт.")
    for ax in axes:
        ax.set(xticks=x, xticklabels=labels, xlabel="Группа по train")
        ax.grid(axis="x", visible=False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=4, fontsize=8)
    return fig


def plot_rolling(losses):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained")
    for model in MODELS:
        subset = losses.loc[losses["model"].eq(model)]
        lead = subset.groupby("lead")["scaled_pinball"].mean()
        origin = subset.groupby("origin")["scaled_pinball"].mean()
        axes[0].plot(
            lead.index,
            lead,
            color=COLORS[model],
            marker="o",
            ms=3,
            lw=1.6,
            label=MODEL_LABELS[model],
        )
        axes[1].plot(
            origin.index + pd.Timedelta(days=1),
            origin,
            color=COLORS[model],
            marker="D",
            ms=4,
            lw=1.6,
            label=MODEL_LABELS[model],
        )
    axes[0].set(
        title="Ошибка на каждом шаге вперёд",
        xlabel="Шаг прогноза, дней",
        ylabel="Средний scaled pinball",
        xticks=[1, 3, 7, 10, 14],
    )
    axes[1].set(
        title="Ошибка в четырёх тестовых окнах",
        xlabel="Первый день прогнозного окна",
        ylabel="Средний scaled pinball",
    )
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    axes[1].xaxis.set_major_locator(
        mdates.WeekdayLocator(byweekday=mdates.TH, interval=2)
    )
    for ax in axes:
        ax.grid(axis="x", visible=False)
    axes[0].legend()
    return fig
