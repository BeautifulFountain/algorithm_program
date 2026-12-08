from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import ensure_parent, load_config, project_path, save_json, set_seed
from .data import StockWindowDataset, load_datasets, make_loaders
from .metrics import regression_metrics
from .models import build_model, parameter_count


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def weighted_smooth_l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    component = nn.functional.smooth_l1_loss(prediction, target, reduction="none", beta=0.02)
    weights = prediction.new_tensor([1.0, 2.0])
    return (component * weights).mean()


@torch.no_grad()
def average_loss(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    losses = []
    for x, y, *_ in loader:
        losses.append(weighted_smooth_l1(model(x.to(device)), y.to(device)).item() * len(x))
    return float(sum(losses) / len(loader.dataset))


def fit_model(model: nn.Module, train_loader, val_loader, config: dict, device: torch.device, epochs: int | None = None):
    training = config["training"]
    max_epochs = int(epochs or training["epochs"])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    patience = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        for x, y, *_ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_smooth_l1(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
            optimizer.step()
            running += loss.item() * len(x)
        train_loss = running / len(train_loader.dataset)
        val_loss = average_loss(model, val_loader, device)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]})
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= int(training["patience"]):
                break
    model.load_state_dict(best_state)
    return history, time.perf_counter() - started


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    low_pred, high_pred, low_true, high_true, sample_losses = [], [], [], [], []
    for x, y, base_close, actual_low, actual_high, _ in loader:
        ratio = model(x.to(device)).cpu()
        pred_low = ratio[:, 0] * base_close
        pred_high = pred_low + ratio[:, 1] * base_close
        per_sample = nn.functional.smooth_l1_loss(ratio, y, reduction="none", beta=0.02).mean(dim=1)
        low_pred.append(pred_low.numpy())
        high_pred.append(pred_high.numpy())
        low_true.append(actual_low.numpy())
        high_true.append(actual_high.numpy())
        sample_losses.append(per_sample.numpy())
    return {
        "low_pred": np.concatenate(low_pred),
        "high_pred": np.concatenate(high_pred),
        "low_true": np.concatenate(low_true),
        "high_true": np.concatenate(high_true),
        "sample_loss": np.concatenate(sample_losses),
    }


def train_one(
    name: str,
    config_path: str = "config.yaml",
    seed: int | None = None,
    epochs: int | None = None,
    save: bool = True,
    tag: str = "",
):
    config = load_config(config_path)
    seed = int(seed if seed is not None else config["project"]["seed"])
    set_seed(seed)
    device = choose_device(str(config["project"]["device"]))
    bundle = load_datasets(config_path)
    train_loader, val_loader, test_loader = make_loaders(bundle, int(config["training"]["batch_size"]), seed)
    model = build_model(name, config)
    history, elapsed = fit_model(model, train_loader, val_loader, config, device, epochs)
    predictions = predict(model, test_loader, device)
    metrics = regression_metrics(predictions["low_true"], predictions["high_true"], predictions["low_pred"], predictions["high_pred"])
    metrics.update({"model": name, "seed": seed, "parameters": parameter_count(model), "train_seconds": elapsed, "best_epoch": int(np.argmin([row["val_loss"] for row in history]) + 1), "device": str(device)})
    if save:
        stem = f"{name}_{tag}" if tag else name
        checkpoint = ensure_parent(f"checkpoints/{stem}.pt")
        torch.save({"model": model.state_dict(), "config": config, "metrics": metrics}, checkpoint)
        save_json(metrics, f"results/{stem}_metrics.json")
        import pandas as pd

        pd.DataFrame(history).to_csv(ensure_parent(f"results/{stem}_history.csv"), index=False)
        prediction_frame = pd.DataFrame({
            "target_date": bundle.test.dates,
            "true_low": predictions["low_true"], "pred_low": predictions["low_pred"],
            "true_high": predictions["high_true"], "pred_high": predictions["high_pred"],
            "sample_loss": predictions["sample_loss"],
        })
        prediction_frame.to_csv(ensure_parent(f"results/{stem}_predictions.csv"), index=False)
    print(f"{name}: MAE={metrics['mean_mae']:.4f}, invalid={metrics['invalid_interval_rate']:.2%}, epoch={metrics['best_epoch']}")
    return model, metrics, history, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="训练单个模型")
    parser.add_argument(
        "--model",
        choices=["transformer", "decay_pool", "decay_interval"],
        default="decay_interval",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    train_one(args.model, args.config, args.seed, args.epochs, tag=args.tag)


if __name__ == "__main__":
    main()

