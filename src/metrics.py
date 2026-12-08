from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(low_true: np.ndarray, high_true: np.ndarray, low_pred: np.ndarray, high_pred: np.ndarray) -> dict[str, float]:
    output: dict[str, float] = {}
    for name, true, pred in (("low", low_true, low_pred), ("high", high_true, high_pred)):
        output[f"{name}_mae"] = float(mean_absolute_error(true, pred))
        output[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(true, pred)))
        output[f"{name}_r2"] = float(r2_score(true, pred))
        output[f"{name}_smape"] = float(np.mean(2 * np.abs(pred - true) / (np.abs(true) + np.abs(pred) + 1e-8)) * 100)
    output["mean_mae"] = (output["low_mae"] + output["high_mae"]) / 2
    output["invalid_interval_rate"] = float(np.mean(high_pred < low_pred))
    return output

