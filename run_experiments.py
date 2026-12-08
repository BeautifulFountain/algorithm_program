"""已下载数据后的完整复现实验入口。"""

from src.analyze import run as run_analysis
from src.stability import run as run_stability
from src.train import train_one


if __name__ == "__main__":
    train_one("transformer")
    train_one("decay_pool", tag="adaptive_v1")
    train_one("decay_interval", tag="adaptive_v1")
    run_stability("decay_pool")
    run_analysis()
