"""Exercise nondefault policy shapes without loading pretrained weights."""

import unittest
from unittest.mock import patch

import torch

from nano_pi0.inference import predict_action_chunk
from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.normalizer import Normalizer
from nano_pi0.training.checkpoint import checkpoint_model_config


class ModelSettingsTests(unittest.TestCase):
    def test_configured_inference(self):
        """Run a real decoder with a short horizon and a synthetic VLM token width."""
        settings = {
            "action_chunk_size": 3,
            "action_expert": {"d_model": 16, "nhead": 2, "num_layers": 1},
        }
        with patch("nano_pi0.nano_pi0.SmolVLM2Wrapper") as wrapper:
            wrapper.return_value.d_vlm = 11
            wrapper.return_value.return_value = (torch.zeros(1, 2, 11), torch.ones(1, 2))
            model = NanoPi0(**settings).eval()
        self.assertEqual(model.action_expert.vlm_projection.weight.shape, (16, 11))
        self.assertEqual(len(model.action_expert.decoder.layers), 1)
        self.assertEqual(model.action_expert.nhead, 2)
        normalizer = Normalizer(
            actions_mean=torch.zeros(7),
            actions_std=torch.ones(7),
            robot_states_mean=torch.zeros(9),
            robot_states_std=torch.ones(9),
        )
        actions = predict_action_chunk(
            policy={"model": model, "normalizer": normalizer, "device": torch.device("cpu")},
            instructions=["pick"],
            robot_states=torch.zeros(1, 9),
            cam_obs=(),
            num_action_steps=1,
        )
        self.assertEqual(actions.shape, (1, 3, 7))

    def test_legacy_checkpoint_settings(self):
        """Older checkpoints retain the original architecture regardless of current YAML."""
        settings = checkpoint_model_config({"config": {}})
        self.assertEqual(settings["action_chunk_size"], 50)
        self.assertEqual(settings["action_expert"], {"d_model": 128, "nhead": 4, "num_layers": 10})
