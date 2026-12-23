"""Train Nano Pi 0 on LIBERO action chunks."""

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.training.config import CONFIG_PATH, load_config
from nano_pi0.training.data import build_data
from nano_pi0.training.engine import train_one_epoch, validate
from nano_pi0.training.logging import log_epoch, tensorboard_writer


def train(*, config_path=CONFIG_PATH):
    """Prepare one experiment and run its epoch schedule."""
    config = load_config(path=config_path)
    validation = config["validation"]
    logging = config["tensorboard"]
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    device = torch.device("cuda")

    # Seed model initialization and training randomness on CPU and CUDA.
    torch.manual_seed(config["seed"])
    train_loader, val_loader, normalizer = build_data(config)
    model = NanoPi0().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    global_step = 0

    with tensorboard_writer(settings=logging, has_validation=val_loader is not None) as writer:
        for epoch in range(1, config["epochs"] + 1):
            train_loss, global_step = train_one_epoch(
                model=model,
                optimizer=optimizer,
                normalizer=normalizer,
                dataloader=train_loader,
                device=device,
                global_step=global_step,
                writer=writer,
                log_interval=logging["log_every_n_steps"],
            )

            # Only report validation results computed during this epoch.
            val_loss = None
            if val_loader is not None and epoch % validation["every_n_epochs"] == 0:
                val_loss = validate(
                    model=model,
                    normalizer=normalizer,
                    dataloader=val_loader,
                    device=device,
                    seed=config["seed"],
                )
            log_epoch(writer=writer, epoch=epoch, train_loss=train_loss, val_loss=val_loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    train(config_path=args.config)
