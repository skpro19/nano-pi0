"""Offline checks for the production-loop benchmark probes."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nano_pi0.benchmarking.baseline import Baseline, rollout
from scripts.benchmark_rollouts import CONFIG, train


class BenchmarkTest(unittest.TestCase):
    def test_schedule(self):
        """Keep the locked workload apart from production step count and logging."""
        config = train.load_config(path=CONFIG)
        expected = train.load_config(path=CONFIG.with_name("vast-train.yaml"))
        expected["num_steps"] = 800
        expected["tensorboard"]["enabled"] = True
        expected["wandb"]["enabled"] = False
        expected["wandb"]["group"] = "benchmark"
        expected["validation"]["enabled"] = True
        # benchmark-dataloader.yaml pins this file's exact bytes, including max_env_steps.
        expected["rollout"]["enabled"] = True
        expected["rollout"]["max_env_steps"] = 300
        expected["rollout"]["execute_action_steps"] = 20
        expected["vlm_feature_cache"]["enabled"] = False
        self.assertEqual(config, expected)
        self.assertTrue(config["validation"]["enabled"])
        self.assertEqual(config["validation"]["every_n_steps"], 200)
        self.assertEqual(config["checkpoint"]["save_every_n_steps"], 200)

    def test_measurements(self):
        """Exercise two complete intervals and check nested timing and restoration."""
        class Run:
            def save_step(self, **kwargs):
                pass

        restored = []

        def restore_state(*, wrapper, state):
            restored.append((wrapper, state))
            return "observation"

        @contextmanager
        def episode():
            observation = rollout._restore_benchmark_state(wrapper="wrapper", state="state")
            sim = SimpleNamespace(render=lambda: None)
            yield SimpleNamespace(sim=sim, step=lambda: sim.render()), None, observation

        def evaluate():
            with rollout.open_benchmark_episode() as (env, _, _):
                rollout.prepare_inputs()
                rollout.predict_action_chunk()
                env.step()
            return [{"steps": 1, "success": True}]

        module = SimpleNamespace(tensorboard_writer=lambda **kw: nullcontext(), validate=lambda: 1,
                                 CheckpointRun=Run, evaluate_rollouts=evaluate)
        profile = Baseline(synchronize=lambda: None, interval=200)
        with patch.multiple(rollout, create=True, open_benchmark_episode=episode,
                            _restore_benchmark_state=restore_state,
                            prepare_inputs=lambda: None, predict_action_chunk=lambda: None):
            with profile.instrument(module), module.tensorboard_writer(run_id="test"):
                for step in (200, 400):
                    self.assertEqual(module.validate(), 1)
                    Run().save_step(step=step, success_rate=None)
                    self.assertTrue(module.evaluate_rollouts()[0]["success"])
                    Run().save_step(step=step, success_rate=1.0)
            self.assertIs(rollout.open_benchmark_episode, episode)
        self.assertIs(module.evaluate_rollouts, evaluate)
        self.assertEqual(restored, [("wrapper", "state"), ("wrapper", "state")])
        summary = profile.summary(steps=400, trials_per_round=1)
        self.assertEqual([row["warmup"] for row in summary], [True, False])
        self.assertEqual(summary[1]["env_steps"], 1)
        self.assertGreaterEqual(summary[1]["step_excluding_render_s"], 0)
        with self.assertRaises(RuntimeError):
            profile.summary(steps=400, trials_per_round=2)
