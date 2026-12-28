"""Offline checks for the production-loop benchmark probes."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nano_pi0.benchmarking.baseline import Baseline, rollout
from scripts.benchmark_rollouts import CONFIG, train


class BenchmarkTest(unittest.TestCase):
    def test_schedule(self):
        """Only shorten the production run and switch to local benchmark logging."""
        expected = train.load_config(path=CONFIG.with_name("vast-train.yaml"))
        expected["num_steps"] = 800
        expected["tensorboard"]["enabled"] = True
        expected["wandb"]["enabled"] = False
        self.assertEqual(train.load_config(path=CONFIG), expected)
        for key in ("validation", "rollout"):
            self.assertEqual(expected[key]["every_n_steps"], 200)

    def test_measurements(self):
        """Exercise two complete intervals and check nested timing and restoration."""
        class Run:
            def save_step(self, **kwargs):
                pass

        @contextmanager
        def episode():
            rollout.resolve_model_assets()
            sim = SimpleNamespace(render=lambda: None)
            yield SimpleNamespace(sim=sim, step=lambda: sim.render()), None, None

        def evaluate():
            with rollout.open_episode() as (env, _, _):
                rollout.prepare_inputs()
                rollout.predict_action_chunk()
                env.step()
            return [{"steps": 1, "success": True}]

        module = SimpleNamespace(tensorboard_writer=lambda **kw: nullcontext(), validate=lambda: 1,
                                 CheckpointRun=Run, evaluate_rollouts=evaluate)
        profile = Baseline(synchronize=lambda: None, interval=200)
        with patch.multiple(rollout, open_episode=episode, resolve_model_assets=lambda: None,
                            prepare_inputs=lambda: None, predict_action_chunk=lambda: None):
            with profile.instrument(module), module.tensorboard_writer(run_id="test"):
                for step in (200, 400):
                    self.assertEqual(module.validate(), 1)
                    Run().save_step(step=step, success_rate=None)
                    self.assertTrue(module.evaluate_rollouts()[0]["success"])
                    Run().save_step(step=step, success_rate=1.0)
            self.assertIs(rollout.open_episode, episode)
        self.assertIs(module.evaluate_rollouts, evaluate)
        summary = profile.summary(steps=400, trials_per_round=1)
        self.assertEqual([row["warmup"] for row in summary], [True, False])
        self.assertEqual(summary[1]["env_steps"], 1)
        self.assertGreaterEqual(summary[1]["step_excluding_render_s"], 0)
        with self.assertRaises(RuntimeError):
            profile.summary(steps=400, trials_per_round=2)
