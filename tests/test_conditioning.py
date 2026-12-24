"""Exercise the validation interventions with deterministic synthetic observations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch
from torch.utils.data import DataLoader, Subset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.plugins.custom_scalar.layout_pb2 import Layout

from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.training.conditioning import ConditioningProbe, donor_indices
from nano_pi0.training.config import load_config, validate_config
from nano_pi0.training.engine import validate
from nano_pi0.training.logging import log_epoch, tensorboard_writer


class Frames:
    """Use the sample index as a visible identifier in each observation."""

    episode = [f"episode_{i // 5}" for i in range(25)]

    def __getitem__(self, index):
        value = torch.tensor(float(index))
        return {
            "instructions": str(index),
            "cameras": {"eye_in_hand_rgb": value + 100, "agentview_rgb": value},
            "robot_states": value,
            "actions": torch.zeros(2, 1),
            "is_padded": torch.tensor([False, index % 2 == 0]),
        }


class ConditioningTests(unittest.TestCase):
    def test_permutation(self):
        """Donors are reproducible and cross episode boundaries when possible."""
        episodes = Frames.episode
        donors = donor_indices(episodes=episodes, seed=42)
        self.assertEqual(donors, donor_indices(episodes=episodes, seed=42))
        self.assertEqual(sorted(donors), list(range(len(episodes))))
        for index, donor in enumerate(donors):
            self.assertNotEqual(episodes[index], episodes[donor])
        self.assertEqual(donor_indices(episodes=[0] * 4, seed=42), [2, 3, 0, 1])
        self.assertEqual(donor_indices(episodes=[0], seed=42), [])

    def test_paired_validation(self):
        """Compare real validation and probe paths, including a final singleton batch."""
        subset = Subset(Frames(), list(range(25)))
        loader = DataLoader(subset, batch_size=8)
        probe = ConditioningProbe(subset=subset, seed=42, device="cpu")
        normalizer = Mock()
        normalizer.normalize.side_effect = lambda robot_states, actions_padded: (actions_padded, robot_states * 2)
        # Exercise the actual policy's forward and encoding methods without loading weights.
        model = Mock(spec=NanoPi0, action_expert=Mock(), vlm=Mock())
        model.side_effect = lambda **kwargs: NanoPi0.forward(model, **kwargs)
        model.encode_observations.side_effect = lambda **kwargs: NanoPi0.encode_observations(model, **kwargs)
        model.action_expert.vlm_projection.weight.dtype = torch.float32

        def encode(*, instructions, images):
            """Both views must come from a single donor; text stays with the recipient."""
            self.assertTrue(torch.equal(images[1], images[0] + 100))
            return images[0], torch.ones_like(images[0])

        def predict(*, vlm_tokens, robot_states, noisy_actions, **kwargs):
            """Expose the two inputs as a simple predictable velocity."""
            return (vlm_tokens + robot_states)[:, None, None].expand_as(noisy_actions)

        model.vlm.side_effect = encode
        model.action_expert.side_effect = predict
        args = dict(model=model, normalizer=normalizer, dataloader=loader, device="cpu", seed=42)
        baseline = validate(**args)
        model.reset_mock()
        self.assertEqual(validate(**args, conditioning=probe), baseline)
        self.assertEqual(model.vlm.call_count, 2 * len(loader))
        self.assertEqual(model.action_expert.call_count, 3 * len(loader))
        for i in range(len(loader)):
            calls = model.action_expert.call_args_list[3 * i:3 * i + 3]
            correct, state, camera = [call.kwargs for call in calls]
            for key in ("tau", "noisy_actions", "is_padded"):
                self.assertIs(correct[key], state[key])
                self.assertIs(correct[key], camera[key])
            self.assertIs(correct["vlm_tokens"], state["vlm_tokens"])
            self.assertIs(correct["robot_states"], camera["robot_states"])
            donors = torch.tensor(probe.donors[8 * i:8 * i + 8])
            self.assertTrue(torch.equal(camera["vlm_tokens"], donors))
            self.assertTrue(torch.equal(state["robot_states"], donors * 2))
            views = model.vlm.call_args_list[2 * i:2 * i + 2]
            self.assertEqual(views[0].kwargs["instructions"], views[1].kwargs["instructions"])

        metrics = probe.compute()
        self.assertAlmostEqual(metrics["conditioning/correct_loss"], baseline, places=4)
        for name in ("camera", "state"):
            gap = metrics[f"conditioning/{name}/loss_gap"]
            self.assertAlmostEqual(gap, metrics[f"conditioning/{name}/shuffled_loss"] - baseline, places=4)
        self._check_events(probe)

    def _check_events(self, probe):
        """Read back paired charts and ensure the skipped epoch has no diagnostic point."""
        with TemporaryDirectory() as root:
            with tensorboard_writer(
                settings={"enabled": True, "log_dir": root},
                has_validation=True,
                run_id="probe",
                conditioning_enabled=True,
            ) as writer:
                log_epoch(writer=writer, epoch=4, train_loss=1., val_loss=1.)
                log_epoch(writer=writer, epoch=5, train_loss=1., val_loss=1., conditioning=probe)
            events = EventAccumulator(str(Path(root) / "probe" / "val")).Reload()
            event, = events.Tensors("custom_scalars__config__")
            layout = Layout.FromString(event.tensor_proto.string_val[0])
            charts = layout.category[-1].chart
            self.assertEqual(len(charts), 8)
            tags = {tag for chart in charts for tag in chart.multiline.tag}
            self.assertEqual(tags, set(probe.compute()))
            for tag in tags:
                self.assertEqual([event.step for event in events.Scalars(tag)], [5])

    def test_settings(self):
        """Reject invalid probe switches and nonpositive or fractional intervals."""
        config = load_config()
        for enabled, interval in ((1, 5), (True, 0), (True, 1.5), (True, True)):
            settings = {"enabled": enabled, "every_n_epochs": interval}
            with self.assertRaisesRegex(ValueError, "conditioning"):
                validate_config({**config, "diagnostics": {"conditioning": settings}})
