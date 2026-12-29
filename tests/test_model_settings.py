"""Exercise nondefault policy shapes without loading pretrained weights."""

import unittest
from unittest.mock import patch

import torch

from nano_pi0.inference import predict_action_chunk
from nano_pi0.nano_pi0 import NanoPi0, VlmMetadata
from nano_pi0.normalizer import Normalizer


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

    def test_cached_metadata_defers_vlm_loading(self):
        """Cached training can build the expert without allocating VLM weights."""
        settings = {
            "action_chunk_size": 3,
            "action_expert": {"d_model": 16, "nhead": 2, "num_layers": 1},
        }
        class FakeLoadedVlm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model_path = "fake/vlm"
                self.revision = "rev"
                self.d_vlm = 11

        metadata = VlmMetadata(model_path="fake/vlm", revision="rev", d_vlm=11)
        with patch("nano_pi0.nano_pi0.SmolVLM2Wrapper") as wrapper:
            wrapper.return_value = FakeLoadedVlm()
            model = NanoPi0(**settings, vlm=metadata)
            wrapper.assert_not_called()
            self.assertEqual(model.action_expert.vlm_projection.weight.shape, (16, 11))
            self.assertEqual(model.vlm.model_path, "fake/vlm")
            self.assertEqual(model.vlm.revision, "rev")
            with self.assertRaisesRegex(RuntimeError, "not loaded"):
                model.encode_observations(instructions=["pick"], cam_obs=())
            model.load_vlm()
        wrapper.assert_called_once_with(revision="rev")
