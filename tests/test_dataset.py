import numpy as np
import pandas as pd

from src.build_dataset import FEATURE_COLUMNS, chronological_split, make_samples


def synthetic_feature_frame(rows: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=rows, freq="B")
    close = np.linspace(10.0, 12.0, rows)
    frame = pd.DataFrame({"date": dates, "close": close, "high": close + 0.2, "low": close - 0.2})
    for index, name in enumerate(FEATURE_COLUMNS):
        frame[name] = np.arange(rows, dtype=float) + index / 100
    return frame


def test_label_uses_next_trading_day() -> None:
    frame = synthetic_feature_frame()
    samples = make_samples(frame, window=20)
    first = samples.iloc[0]
    assert first["sample_end_date"] == frame.iloc[19]["date"].strftime("%Y-%m-%d")
    assert first["target_date"] == frame.iloc[20]["date"].strftime("%Y-%m-%d")
    assert np.isclose(first["target_high"], frame.iloc[20]["high"])
    assert np.isclose(first["target_low"], frame.iloc[20]["low"])


def test_split_preserves_time_order() -> None:
    samples = make_samples(synthetic_feature_frame(), window=20)
    split = chronological_split(samples, 0.7, 0.15)
    assert split.train["target_date"].max() < split.val["target_date"].min()
    assert split.val["target_date"].max() < split.test["target_date"].min()

