"""CPU checks for masked epoch diagnostics and their TensorBoard presentation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.plugins.custom_scalar.layout_pb2 import Layout

from nano_pi0.training.config import load_config, validate_config
from nano_pi0.training.diagnostics import EpochDiagnostics, diagnostic_groups
from nano_pi0.training.logging import log_epoch, tensorboard_writer
from nano_pi0.training.loss import flow_matching_loss


GROUPS = diagnostic_groups({
    "loss_by_tau": True,
    "loss_by_action_component": True,
    "loss_by_horizon": True,
})


class DiagnosticsTests(unittest.TestCase):
    def test_partitions(self):
        """Compare all buckets with independent reference slices across unequal batches."""
        tau = torch.tensor([0., 0.2, 0.4, 0.6, 0.8, 1.])
        errors = torch.arange(6 * 50 * 7, dtype=torch.float32).reshape(6, 50, 7)
        padded = torch.arange(50) >= torch.tensor([50, 42, 31, 20, 11, 1])[:, None]
        errors[padded] = torch.nan
        metric = EpochDiagnostics(groups=GROUPS, device="cpu")
        for part in (slice(0, 5), slice(5, 6)):
            metric.update(squared_errors=errors[part], tau=tau[part], is_padded=padded[part])

        reference = {
            "tau": [errors[i] for i in range(4)] + [errors[4:]],
            "component": [errors[:, :, :3], errors[:, :, 3:6], errors[:, :, 6:]],
            "horizon": errors.split(10, dim=1),
        }
        result = metric.compute()
        for group, parts in reference.items():
            with self.subTest(group=group):
                weighted_sum = 0
                for label, part in zip(GROUPS[group], parts, strict=True):
                    mean = result[group][label]
                    self.assertAlmostEqual(mean, part.double().nanmean().item())
                    weighted_sum += mean * part.isfinite().sum().item()
                self.assertAlmostEqual(weighted_sum, errors.double().nansum().item())

    def test_optional_groups_and_empty_buckets(self):
        """Do not log missing observations as zero errors."""
        groups = diagnostic_groups({"loss_by_tau": True, "loss_by_horizon": True})
        metric = EpochDiagnostics(groups=groups, device="cpu")
        metric.update(
            squared_errors=torch.zeros(1, 50, 7),
            tau=torch.tensor([0.3]),
            is_padded=torch.arange(50)[None, :] >= 2,
        )
        self.assertEqual(metric.compute(), {"tau": {"0.2_to_0.4": 0.0}, "horizon": {"01_to_10": 0.0}})
        self.assertEqual(diagnostic_groups({}), {})

    def test_diagnostics_preserve_loss_gradients_and_rng(self):
        """Compare identical flow-matching steps with and without observation."""
        actions = torch.ones(2, 50, 7)
        states = torch.zeros(2, 9)
        batch = {
            "actions": actions, "robot_states": states, "instructions": ["a", "b"],
            "agentview_rgb": torch.zeros(2), "eye_in_hand_rgb": torch.zeros(2),
            "is_padded": torch.arange(50) >= torch.tensor([[50], [10]]),
        }
        normalizer = Mock()
        normalizer.normalize.return_value = actions, states
        metric = EpochDiagnostics(groups=GROUPS, device="cpu")
        results = []
        for diagnostics in (None, metric):
            weight = torch.tensor(0.5, requires_grad=True)
            rng = torch.Generator().manual_seed(42)
            loss, count = flow_matching_loss(
                model=lambda noisy_actions, **kwargs: weight * noisy_actions,
                normalizer=normalizer,
                batch=batch,
                device="cpu",
                noise_generator=rng,
                diagnostics=diagnostics,
            )
            loss.backward()
            results.append((loss.item(), count, weight.grad.item(), rng.get_state().tolist()))
        self.assertEqual(results[0], results[1])
        self.assertFalse(any(total.requires_grad for total in metric.totals.values()))
        self.assertEqual(len(metric.compute()["component"]), 3)

    def test_tensorboard_layout_and_skipped_validation(self):
        """Verify the serialized chart layout and both independent scalar histories."""
        train = EpochDiagnostics(groups=GROUPS, device="cpu")
        val = EpochDiagnostics(groups=GROUPS, device="cpu")
        for metric, value in ((train, 1.), (val, 2.)):
            metric.update(
                squared_errors=torch.full((5, 50, 7), value),
                tau=torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9]),
                is_padded=torch.zeros(5, 50, dtype=torch.bool),
            )
        with TemporaryDirectory() as root:
            settings = {"enabled": True, "log_dir": root}
            with tensorboard_writer(
                settings=settings, has_validation=True, run_id="test", groups=GROUPS
            ) as writer:
                log_epoch(writer=writer, epoch=1, train_loss=1., val_loss=None, train_diagnostics=train)
                log_epoch(
                    writer=writer, epoch=2, train_loss=1., val_loss=2.,
                    train_diagnostics=train, val_diagnostics=val,
                )
            events = EventAccumulator(str(Path(root) / "test")).Reload()
            layout_event, = events.Tensors("custom_scalars__config__")
            layout = Layout.FromString(layout_event.tensor_proto.string_val[0])
            pairs = [list(chart.multiline.tag) for group in layout.category for chart in group.chart]
            self.assertEqual(len(pairs), 14)
            for group, labels in GROUPS.items():
                for label in labels:
                    train_tag = f"{group}/train/{label}"
                    val_tag = f"{group}/val/{label}"
                    self.assertIn([train_tag, val_tag], pairs)
                    self.assertEqual([(e.step, e.value) for e in events.Scalars(train_tag)], [(1, 1.), (2, 1.)])
                    self.assertEqual([(e.step, e.value) for e in events.Scalars(val_tag)], [(2, 2.)])

    def test_config_flags(self):
        """Reject misspelled settings and non-boolean switches."""
        config = load_config()
        for invalid in (None, {"unknown": True}, {"loss_by_tau": 1}):
            with self.assertRaisesRegex(ValueError, "diagnostics"):
                validate_config({**config, "diagnostics": invalid})
