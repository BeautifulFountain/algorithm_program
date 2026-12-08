from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .common import ensure_parent, load_config, save_json, set_seed
from .data import load_datasets
from .models import build_model
from .train import choose_device, fit_model


class ReplacedSampleDataset(Dataset):
    """保持样本数不变，仅用另一个训练样本替换指定位置。"""

    def __init__(self, base: Dataset, replaced_index: int, donor_index: int):
        self.base = base
        self.replaced_index = replaced_index
        self.donor_index = donor_index

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        return self.base[self.donor_index if index == self.replaced_index else index]


@torch.no_grad()
def ratio_predictions(model, loader, device) -> np.ndarray:
    model.eval()
    return np.concatenate([model(x.to(device)).cpu().numpy() for x, *_ in loader])


def trained_predictions(name, train_set, val_loader, test_loader, config, device, seed, epochs):
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=int(config["training"]["batch_size"]), shuffle=True, generator=generator)
    model = build_model(name, config)
    fit_model(model, train_loader, val_loader, config, device, epochs=epochs)
    return ratio_predictions(model, test_loader, device)


def run(model_name: str = "decay_pool", config_path: str = "config.yaml") -> dict:
    config = load_config(config_path)
    bundle = load_datasets(config_path)
    device = choose_device(str(config["project"]["device"]))
    batch_size = int(config["training"]["batch_size"])
    val_loader = DataLoader(bundle.val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(bundle.test, batch_size=batch_size, shuffle=False)
    trials = int(config["stability"]["trials"])
    epochs = int(config["stability"]["epochs"])
    rng = np.random.default_rng(int(config["project"]["seed"]))
    rows = []

    for trial in range(trials):
        replaced, donor = rng.choice(len(bundle.train), size=2, replace=False)
        seed = int(config["project"]["seed"]) + trial
        original = trained_predictions(model_name, bundle.train, val_loader, test_loader, config, device, seed, epochs)
        changed_set = ReplacedSampleDataset(bundle.train, int(replaced), int(donor))
        changed = trained_predictions(model_name, changed_set, val_loader, test_loader, config, device, seed, epochs)
        absolute = np.abs(original - changed)
        rows.append({
            "trial": trial + 1,
            "replaced_index": int(replaced),
            "donor_index": int(donor),
            "mean_prediction_change": float(absolute.mean()),
            "max_prediction_change": float(absolute.max()),
            "p95_prediction_change": float(np.quantile(absolute, 0.95)),
        })
        print(f"稳定性 {trial + 1}/{trials}: mean={rows[-1]['mean_prediction_change']:.6f}")

    frame = pd.DataFrame(rows)
    frame.to_csv(ensure_parent("results/stability_trials.csv"), index=False)
    summary = {
        "model": model_name,
        "definition": "训练集仅替换一个样本，成对训练采用相同随机种子",
        "trials": trials,
        "epochs_per_training": epochs,
        "hypothesis_stability_mean": float(frame["mean_prediction_change"].mean()),
        "hypothesis_stability_std": float(frame["mean_prediction_change"].std(ddof=1)),
        "empirical_uniform_stability_max": float(frame["max_prediction_change"].max()),
        "p95_change_mean": float(frame["p95_prediction_change"].mean()),
    }
    save_json(summary, "results/stability_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="单样本替换稳定性实验")
    parser.add_argument("--model", default="decay_pool", choices=["transformer", "decay_pool", "decay_interval"])
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(run(args.model, args.config))


if __name__ == "__main__":
    main()
