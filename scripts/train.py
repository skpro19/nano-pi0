import argparse
from pathlib import Path
import sys

import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.data import LiberoSpatialDataset

""" Train the Nano Pi 0 """

CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"


def load_config(path=CONFIG_PATH):
    with open(path) as file:
        return yaml.safe_load(file) or {}


def train(*, config_path=CONFIG_PATH):
    config = load_config(config_path)

    libero_dataset = LiberoSpatialDataset()

    libero_dataloader = DataLoader(
        dataset=libero_dataset,
        batch_size=config["batch_size"],
    )

    pass


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    train(config_path=args.config)