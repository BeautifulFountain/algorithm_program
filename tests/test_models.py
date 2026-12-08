import torch

from src.common import load_config
from src.models import build_model


def test_all_model_output_shapes() -> None:
    config = load_config()
    x = torch.randn(4, config["data"]["window_size"], 16)
    for name in ("transformer", "decay_pool", "decay_interval"):
        assert build_model(name, config)(x).shape == (4, 2)


def test_decay_interval_enforces_nonnegative_range() -> None:
    config = load_config()
    x = torch.randn(8, config["data"]["window_size"], 16)
    output = build_model("decay_interval", config)(x)
    assert torch.all(output[:, 1] >= 0)


def test_decay_interval_enforces_nonnegative_range() -> None:
    config = load_config()
    x = torch.randn(8, config["data"]["window_size"], 16)
    output = build_model("decay_interval", config)(x)
    assert torch.all(output[:, 1] >= 0)

