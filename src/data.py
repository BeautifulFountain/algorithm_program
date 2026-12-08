from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .common import load_config, project_path


class StockWindowDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, window_size: int, feature_dim: int):
        feature_columns = [column for column in frame.columns if column.startswith("x")]
        expected = window_size * feature_dim
        if len(feature_columns) != expected:
            raise ValueError(f"特征列数量为{len(feature_columns)}，预期{expected}。")
        self.x = frame[feature_columns].to_numpy(dtype=np.float32).reshape(-1, window_size, feature_dim)
        self.y = frame[["target_low_ratio", "target_range_ratio"]].to_numpy(dtype=np.float32)
        self.base_close = frame["base_close"].to_numpy(dtype=np.float32)
        self.target_low = frame["target_low"].to_numpy(dtype=np.float32)
        self.target_high = frame["target_high"].to_numpy(dtype=np.float32)
        self.dates = frame["target_date"].astype(str).to_numpy()

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.x[index]),
            torch.from_numpy(self.y[index]),
            torch.tensor(self.base_close[index]),
            torch.tensor(self.target_low[index]),
            torch.tensor(self.target_high[index]),
            index,
        )


@dataclass
class DataBundle:
    train: StockWindowDataset
    val: StockWindowDataset
    test: StockWindowDataset


def load_datasets(config_path: str = "config.yaml") -> DataBundle:
    config = load_config(config_path)
    cfg = config["data"]
    window = int(cfg["window_size"])
    feature_dim = 16
    frames = [pd.read_feather(project_path(cfg[f"{name}_path"])) for name in ("train", "val", "test")]
    datasets = [StockWindowDataset(frame, window, feature_dim) for frame in frames]
    return DataBundle(*datasets)


def make_loaders(bundle: DataBundle, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(bundle.train, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(bundle.val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(bundle.test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

