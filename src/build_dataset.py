from __future__ import annotations

import argparse
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .common import ensure_parent, load_config, project_path, save_json


BASE_COLUMNS = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]
FEATURE_COLUMNS = [
    "open_rel",
    "high_rel",
    "low_rel",
    "close_rel",
    "log_return",
    "intraday_range",
    "body_return",
    "volume_log_change",
    "amount_log_change",
    "turn",
    "pct_chg",
    "ma5_gap",
    "ma10_gap",
    "ma20_gap",
    "volatility5",
    "volatility10",
]


@dataclass
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    for column in BASE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["tradestatus"] = pd.to_numeric(frame["tradestatus"], errors="coerce")
    frame = frame.loc[frame["tradestatus"] == 1].copy()
    frame = frame.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    frame = frame.dropna(subset=BASE_COLUMNS)
    valid_price = (
        (frame[["open", "high", "low", "close", "preclose"]] > 0).all(axis=1)
        & (frame["high"] >= frame[["open", "close", "low"]].max(axis=1))
        & (frame["low"] <= frame[["open", "close", "high"]].min(axis=1))
    )
    frame = frame.loc[valid_price].reset_index(drop=True)
    if len(frame) < 100:
        raise ValueError("清洗后有效数据不足100行，无法构建可靠时间序列样本。")
    return frame


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    previous_close = data["preclose"].replace(0, np.nan)
    data["open_rel"] = data["open"] / previous_close - 1
    data["high_rel"] = data["high"] / previous_close - 1
    data["low_rel"] = data["low"] / previous_close - 1
    data["close_rel"] = data["close"] / previous_close - 1
    data["log_return"] = np.log(data["close"] / previous_close)
    data["intraday_range"] = (data["high"] - data["low"]) / previous_close
    data["body_return"] = (data["close"] - data["open"]) / data["open"]
    data["volume_log_change"] = np.log1p(data["volume"]).diff()
    data["amount_log_change"] = np.log1p(data["amount"]).diff()
    data["pct_chg"] = data["pctChg"] / 100.0
    for period in (5, 10, 20):
        moving_average = data["close"].rolling(period).mean()
        data[f"ma{period}_gap"] = data["close"] / moving_average - 1
    data["volatility5"] = data["log_return"].rolling(5).std()
    data["volatility10"] = data["log_return"].rolling(10).std()
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    return data.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def make_samples(feature_frame: pd.DataFrame, window: int) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    feature_values = feature_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    for end_idx in range(window - 1, len(feature_frame) - 1):
        target_idx = end_idx + 1
        current_close = float(feature_frame.iloc[end_idx]["close"])
        target = feature_frame.iloc[target_idx]
        record: dict[str, float | str] = {
            "sample_end_date": feature_frame.iloc[end_idx]["date"].strftime("%Y-%m-%d"),
            "target_date": target["date"].strftime("%Y-%m-%d"),
            "base_close": current_close,
            "target_low_ratio": float(target["low"] / current_close),
            "target_range_ratio": float((target["high"] - target["low"]) / current_close),
            "target_low": float(target["low"]),
            "target_high": float(target["high"]),
        }
        window_values = feature_values[end_idx - window + 1 : end_idx + 1]
        for step in range(window):
            for feature_idx, feature_name in enumerate(FEATURE_COLUMNS):
                record[f"x{step:02d}_{feature_name}"] = float(window_values[step, feature_idx])
        records.append(record)
    samples = pd.DataFrame.from_records(records)
    if samples.empty or samples.isna().any().any():
        raise ValueError("样本构建失败或样本中存在缺失值。")
    return samples


def chronological_split(samples: pd.DataFrame, train_ratio: float, val_ratio: float) -> SplitFrames:
    total = len(samples)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    if train_end == 0 or val_end <= train_end or val_end >= total:
        raise ValueError("数据集划分比例导致某个子集为空。")
    return SplitFrames(
        train=samples.iloc[:train_end].copy(),
        val=samples.iloc[train_end:val_end].copy(),
        test=samples.iloc[val_end:].copy(),
    )


def fit_and_transform(splits: SplitFrames, scaler_path: str) -> tuple[SplitFrames, list[str]]:
    feature_columns = [column for column in splits.train.columns if column.startswith("x")]
    scaler = StandardScaler()
    scaler.fit(splits.train[feature_columns])
    output_frames: list[pd.DataFrame] = []
    for frame in (splits.train, splits.val, splits.test):
        transformed = frame.copy()
        transformed[feature_columns] = scaler.transform(frame[feature_columns]).astype(np.float32)
        output_frames.append(transformed)
    output = ensure_parent(scaler_path)
    joblib.dump(scaler, output)
    return SplitFrames(*output_frames), feature_columns


def build(config_path: str = "config.yaml") -> SplitFrames:
    config = load_config(config_path)
    cfg = config["data"]
    raw_path = project_path(cfg["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"找不到原始数据：{raw_path}，请先运行下载脚本。")
    raw = pd.read_csv(raw_path)
    cleaned = clean_raw(raw)
    featured = engineer_features(cleaned)
    samples = make_samples(featured, int(cfg["window_size"]))
    all_samples_path = ensure_parent(cfg["samples_path"])
    samples.to_csv(all_samples_path, index=False, encoding="utf-8-sig")

    splits = chronological_split(samples, float(cfg["train_ratio"]), float(cfg["val_ratio"]))
    scaled, flattened_features = fit_and_transform(splits, cfg["scaler_path"])
    for name, frame in (("train", scaled.train), ("val", scaled.val), ("test", scaled.test)):
        output = ensure_parent(cfg[f"{name}_path"])
        frame.reset_index(drop=True).to_feather(output)

    metadata = {
        "raw_data_source": str(raw["source"].iloc[0]) if "source" in raw.columns else "baostock_api",
        "stock_code": cfg["stock_code"],
        "adjust_flag": str(cfg["adjust_flag"]),
        "window_size": int(cfg["window_size"]),
        "feature_names": FEATURE_COLUMNS,
        "feature_dim": len(FEATURE_COLUMNS),
        "flattened_feature_columns": flattened_features,
        "clean_rows": len(cleaned),
        "feature_rows": len(featured),
        "sample_count": len(samples),
        "split_sizes": {"train": len(scaled.train), "val": len(scaled.val), "test": len(scaled.test)},
        "date_ranges": {
            name: [frame["target_date"].iloc[0], frame["target_date"].iloc[-1]]
            for name, frame in (("train", scaled.train), ("val", scaled.val), ("test", scaled.test))
        },
        "normalization": "StandardScaler fitted on training features only",
        "targets": ["target_low_ratio", "target_range_ratio"],
    }
    save_json(metadata, cfg["metadata_path"])
    print(f"清洗后交易日：{len(cleaned)}；可用样本：{len(samples)}")
    print(f"训练/验证/测试：{len(scaled.train)}/{len(scaled.val)}/{len(scaled.test)}")
    print(f"样本CSV：{all_samples_path}")
    return scaled


def main() -> None:
    parser = argparse.ArgumentParser(description="构建滑动窗口样本及Feather数据集")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    build(args.config)


if __name__ == "__main__":
    main()

