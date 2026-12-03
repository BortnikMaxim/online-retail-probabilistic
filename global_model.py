"""Общая GRU с прямым прогнозом непересекающихся квантилей на 14 дней."""

import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class QuantileGRU(nn.Module):
    def __init__(self, hidden_size, head_size):
        super().__init__()
        self.encoder = nn.GRU(input_size=4, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size + 5, head_size), nn.ReLU(), nn.Linear(head_size, 3)
        )
        with torch.no_grad():
            self.decoder[-1].bias.copy_(torch.tensor([-0.3, 0.0, 0.0]))

    def forward(self, history, future, static):
        _, hidden = self.encoder(history)
        context = hidden[-1][:, None, :].expand(-1, future.shape[1], -1)
        inputs = torch.cat(
            [context, future, static[:, None, :].expand(-1, future.shape[1], -1)],
            dim=-1,
        )
        raw = self.decoder(inputs)
        lower = raw[..., :1]
        increments = F.softplus(raw[..., 1:])
        ordered = torch.cat(
            [
                lower,
                lower + increments[..., :1],
                lower + increments.sum(dim=-1, keepdim=True),
            ],
            dim=-1,
        )
        return torch.relu(ordered)


def calendar_features(dates):
    day = dates.dayofweek.to_numpy()
    angle = 2 * np.pi * day / 7
    return np.column_stack([np.sin(angle), np.cos(angle)]).astype(np.float32)


def make_batch(panel, item_ids, origins, config, calendar, include_target=True):
    context, horizon = config["context"], config["horizon"]
    history_index = origins[:, None] - np.arange(context, 0, -1)[None, :]
    future_index = origins[:, None] + np.arange(horizon)[None, :]
    history = panel.values[item_ids[:, None], history_index]
    mask = history_index >= panel.items["first_position"].to_numpy()[item_ids, None]
    scale = np.maximum(
        (history * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1),
        config["scale_floor"],
    ).astype(np.float32)
    encoded = np.concatenate(
        [
            np.log1p(history / scale[:, None])[:, :, None],
            mask[:, :, None].astype(np.float32),
            calendar[history_index],
        ],
        axis=-1,
    )
    future = np.concatenate(
        [
            calendar[future_index],
            np.broadcast_to(
                np.arange(1, horizon + 1, dtype=np.float32)[None, :, None] / horizon,
                (len(item_ids), horizon, 1),
            ),
        ],
        axis=-1,
    )
    activity = ((history > 0) * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
    static = np.column_stack([activity, np.log1p(scale)]).astype(np.float32)
    target = None
    if include_target:
        target = torch.from_numpy(
            (panel.values[item_ids[:, None], future_index] / scale[:, None]).astype(
                np.float32
            )
        )
    return (
        torch.from_numpy(encoded.astype(np.float32)),
        torch.from_numpy(future.astype(np.float32)),
        torch.from_numpy(static),
        target,
        scale,
    )


@torch.inference_mode()
def predict(model, panel, origin, config):
    model.eval()
    calendar = calendar_features(panel.dates)
    predictions = []
    batch_size = config["training"]["batch_size"]
    for start in range(0, len(panel.items), batch_size):
        ids = np.arange(start, min(start + batch_size, len(panel.items)))
        batch = make_batch(
            panel,
            ids,
            np.full(len(ids), origin),
            config,
            calendar,
            include_target=False,
        )
        normalized = model(*batch[:3]).numpy()
        predictions.append(normalized * batch[4][:, None, None])
    return np.concatenate(predictions)


def validation_score(model, panel, origin, config):
    quantiles = np.array(config["quantiles"], dtype=np.float32)
    prediction = predict(model, panel, origin, config)
    actual = panel.values[:, origin : origin + config["horizon"]]
    difference = actual[:, :, None] - prediction
    pinball = np.maximum(quantiles * difference, (quantiles - 1) * difference)
    return float(
        (pinball.mean(axis=(1, 2)) / panel.items["train_scale"].to_numpy()).mean()
    )


def train_candidate(panel, config, hidden_size, progress=False):
    settings = config["training"]
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    model = QuantileGRU(hidden_size, settings["head_size"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    taus = torch.tensor(config["quantiles"], dtype=torch.float32)
    calendar = calendar_features(panel.dates)
    best_score, best_epoch, best_state = float("inf"), 0, None
    curve = []
    n = len(panel.items)
    lows = np.maximum(panel.items["first_position"].to_numpy(), config["context"])
    high = panel.train_stop - config["horizon"] + 1
    validation_origin = panel.position(config["validation_tune_start"])
    for epoch in range(1, settings["max_epochs"] + 1):
        started = time.monotonic()
        model.train()
        ids = np.repeat(np.arange(n), settings["windows_per_item"])
        origins = rng.integers(np.repeat(lows, settings["windows_per_item"]), high)
        order = rng.permutation(len(ids))
        ids, origins = ids[order], origins[order]
        total_loss, total_samples = 0.0, 0
        for start in range(0, len(ids), settings["batch_size"]):
            batch_ids = ids[start : start + settings["batch_size"]]
            batch_origins = origins[start : start + settings["batch_size"]]
            batch = make_batch(panel, batch_ids, batch_origins, config, calendar)
            predicted = model(*batch[:3])
            residual = batch[3][:, :, None] - predicted
            loss = torch.maximum(taus * residual, (taus - 1) * residual).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            total_loss += loss.item() * len(batch_ids)
            total_samples += len(batch_ids)
        score = validation_score(model, panel, validation_origin, config)
        curve.append(
            {
                "hidden_size": hidden_size,
                "epoch": epoch,
                "train_pinball_normalized": total_loss / total_samples,
                "validation_scaled_pinball": score,
                "seconds": time.monotonic() - started,
            }
        )
        if score < best_score - 1e-6:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if progress:
            print(
                f"GRU {hidden_size}, epoch {epoch}: validation = {score:.5f}",
                flush=True,
            )
        if epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    return (
        model,
        curve,
        {
            "hidden_size": hidden_size,
            "best_epoch": best_epoch,
            "validation_score": best_score,
        },
    )


def train_global(panel, config, progress=False):
    import pandas as pd

    curves, candidates = [], []
    selected_model, best = None, float("inf")
    for hidden_size in config["training"]["hidden_candidates"]:
        model, curve, summary = train_candidate(panel, config, hidden_size, progress)
        curves.extend(curve)
        candidates.append(summary)
        if summary["validation_score"] < best:
            selected_model, best = model, summary["validation_score"]
    summary = min(candidates, key=lambda row: row["validation_score"])
    return selected_model, pd.DataFrame(curves), pd.DataFrame(candidates), summary
