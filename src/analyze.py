from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ROOT, ensure_parent, load_config, save_json


DISPLAY = {
    "transformer": "Baseline\nTransformer",
    "decay_pool_adaptive_v1": "Adaptive Decay\n(ours)",
    "decay_interval_adaptive_v1": "Adaptive Decay\n+ Constraint",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def moving_block_bootstrap(values: np.ndarray, block: int, repetitions: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    starts = np.arange(n - block + 1)
    estimates = np.empty(repetitions)
    needed = math.ceil(n / block)
    for index in range(repetitions):
        chosen = rng.choice(starts, size=needed, replace=True)
        sample = np.concatenate([values[start:start + block] for start in chosen])[:n]
        estimates[index] = sample.mean()
    return tuple(float(x) for x in np.quantile(estimates, [0.025, 0.975]))


def run() -> dict:
    config = load_config()
    results = ROOT / "results"
    figures = ROOT / "report" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem, label in DISPLAY.items():
        metrics = read_json(results / f"{stem}_metrics.json")
        rows.append({**metrics, "model": label})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(results / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(comparison))
    width = 0.34
    ax.bar(x - width / 2, comparison["low_mae"], width, label="Low MAE")
    ax.bar(x + width / 2, comparison["high_mae"], width, label="High MAE")
    ax.set_xticks(x, comparison["model"], rotation=0, ha="center")
    ax.set_ylabel("MAE (CNY)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(figures / "model_mae.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    history = pd.read_csv(results / "decay_pool_adaptive_v1_history.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(history["epoch"], history["train_loss"], label="Train")
    ax.plot(history["epoch"], history["val_loss"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Weighted Smooth L1 loss")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    ax.grid(alpha=.25)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(figures / "training_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    prediction = pd.read_csv(results / "decay_pool_adaptive_v1_predictions.csv")
    tail = prediction.tail(180)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(tail["target_date"], tail["true_low"], label="True low", linewidth=1.4)
    ax.plot(tail["target_date"], tail["pred_low"], label="Predicted low", linewidth=1.1)
    ax.plot(tail["target_date"], tail["true_high"], label="True high", linewidth=1.4)
    ax.plot(tail["target_date"], tail["pred_high"], label="Predicted high", linewidth=1.1)
    ax.set_xticks(np.arange(0, len(tail), 30))
    ax.tick_params(axis="x", rotation=0)
    ax.set_ylabel("Price (CNY)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False)
    ax.grid(alpha=.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(figures / "test_predictions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    loss = prediction["sample_loss"].to_numpy()
    bootstrap = {}
    for block in (20, 40, 60):
        bootstrap[str(block)] = moving_block_bootstrap(loss, block, 2000, 42 + block)

    # 归一化截断损失位于[0,1]，给出固定假设的Hoeffding区间；时序相关性另由块自助法处理。
    clipped = np.clip(loss, 0.0, 1.0)
    delta = 0.05
    epsilon = math.sqrt(math.log(2 / delta) / (2 * len(clipped)))
    generalization = {
        "test_samples": len(clipped),
        "clipped_empirical_risk": float(clipped.mean()),
        "confidence": 0.95,
        "hoeffding_epsilon": epsilon,
        "lower_bound": max(0.0, float(clipped.mean()) - epsilon),
        "upper_bound": min(1.0, float(clipped.mean()) + epsilon),
        "moving_block_bootstrap_95pct": bootstrap,
        "bootstrap_repetitions": 2000,
    }
    save_json(generalization, "results/generalization_analysis.json")

    d_model = int(config["model"]["d_model"])
    length = int(config["data"]["window_size"])
    layers = int(config["model"]["num_layers"])
    complexity = {
        "sequence_length": length,
        "hidden_dimension": d_model,
        "encoder_layers": layers,
        "time_complexity": "O(B * E * (L^2*d + L*d^2))",
        "inference_time_complexity": "O(E * (L^2*d + L*d^2))",
        "attention_memory_complexity": "O(E * L^2 + L*d)",
        "adaptive_decay_pooling_extra_time": "O(L*d)",
        "adaptive_decay_extra_parameters": int(comparison.iloc[1]["parameters"] - comparison.iloc[0]["parameters"]),
    }
    save_json(complexity, "results/complexity_analysis.json")
    print(comparison[["model", "mean_mae", "parameters", "train_seconds"]].to_string(index=False))
    return {"generalization": generalization, "complexity": complexity}


if __name__ == "__main__":
    run()
