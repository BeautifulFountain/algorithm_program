from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LearnablePositionEncoding(nn.Module):
    def __init__(self, max_length: int, d_model: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(1, max_length, d_model))
        nn.init.normal_(self.embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.embedding[:, : x.size(1)]


class TransformerBackbone(nn.Module):
    def __init__(self, input_dim: int, window_size: int, d_model: int, nhead: int, layers: int, ff: int, dropout: float):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = LearnablePositionEncoding(window_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x) * math.sqrt(self.input_projection.out_features)
        return self.norm(self.encoder(self.position(x)))


class TransformerBaseline(nn.Module):
    """原始Transformer：均值池化并直接回归低价比例和振幅比例。"""

    def __init__(self, input_dim: int, window_size: int, d_model: int, nhead: int, layers: int, ff: int, dropout: float):
        super().__init__()
        self.backbone = TransformerBackbone(input_dim, window_size, d_model, nhead, layers, ff, dropout)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x).mean(dim=1))


class TemporalDecayTaskPooling(nn.Module):
    """根据窗口市场状态，为两个目标生成不同的单调时间衰减强度。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(2, d_model))
        self.decay_network = nn.Linear(d_model, 2)
        nn.init.xavier_uniform_(self.queries)
        nn.init.zeros_(self.decay_network.weight)
        nn.init.constant_(self.decay_network.bias, -2.0)
        self.scale = math.sqrt(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        content = torch.einsum("bld,td->btl", x, self.queries) / self.scale
        age = torch.linspace(1.0, 0.0, x.size(1), device=x.device, dtype=x.dtype)
        decay = F.softplus(self.decay_network(x.mean(dim=1))).unsqueeze(-1)
        scores = content - decay * age.view(1, 1, -1)
        weights = scores.softmax(dim=-1)
        pooled = torch.einsum("btl,bld->btd", weights, x)
        return pooled[:, 0], pooled[:, 1]


class TemporalDecayTransformer(nn.Module):
    """基础Transformer + 双目标时间衰减池化 + 可选物理一致性区间头。"""

    def __init__(
        self, input_dim: int, window_size: int, d_model: int, nhead: int,
        layers: int, ff: int, dropout: float, constrained_output: bool,
    ):
        super().__init__()
        self.backbone = TransformerBackbone(input_dim, window_size, d_model, nhead, layers, ff, dropout)
        self.pool = TemporalDecayTaskPooling(d_model)
        self.constrained_output = constrained_output
        self.low_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.range_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        if constrained_output:
            nn.init.constant_(self.range_head[-1].bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low_state, range_state = self.pool(self.backbone(x))
        low = self.low_head(low_state)
        raw_range = self.range_head(range_state)
        price_range = F.softplus(raw_range) if self.constrained_output else raw_range
        return torch.cat([low, price_range], dim=-1)


def build_model(name: str, config: dict, input_dim: int = 16) -> nn.Module:
    data_cfg = config["data"]
    model_cfg = config["model"]
    common = dict(
        input_dim=input_dim,
        window_size=int(data_cfg["window_size"]),
        d_model=int(model_cfg["d_model"]),
        nhead=int(model_cfg["nhead"]),
        layers=int(model_cfg["num_layers"]),
        ff=int(model_cfg["dim_feedforward"]),
        dropout=float(model_cfg["dropout"]),
    )
    if name == "transformer":
        return TransformerBaseline(**common)
    if name in {"decay_pool", "decay_interval"}:
        return TemporalDecayTransformer(**common, constrained_output=name == "decay_interval")
    raise ValueError(f"未知模型：{name}")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

