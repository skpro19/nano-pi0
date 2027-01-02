"""Post-training rollouts share the historical W&B dashboard axes."""

import unittest
from unittest.mock import Mock, patch

from nano_pi0.training.tracking import WandbWriter, wandb_writer


class EvaluationTrackingTests(unittest.TestCase):
    def test_rollout_history_after_final_training_step(self):
        """Use a custom global_step value, never an explicit W&B history step."""
        run = Mock()
        tensorboard = Mock()
        writer = WandbWriter(run=run, tensorboard=tensorboard, last_committed_step=100000)
        writer.pending.update({"global_step": 100001, "train/loss": 0.1})
        for step in (200, 400):
            writer.log_evaluation(step=step, metrics={"rollout/overall/success_rate": 0.75})
        self.assertEqual(writer.last_committed_step, 100000)
        self.assertEqual(writer.pending, {"global_step": 100001, "train/loss": 0.1})
        self.assertEqual([call.args[0]["global_step"] for call in run.log.call_args_list], [200, 400])
        self.assertTrue(all(not call.kwargs for call in run.log.call_args_list))
        run.define_metric.assert_called_once_with(
            "rollout/overall/success_rate", step_metric="global_step", summary="max,last",
        )
        tensorboard.train.add_scalar.assert_not_called()

    def test_same_wandb_run_for_training_and_four_tasks(self):
        """Simulate the original four-task dashboard without accessing W&B."""
        config = {"wandb": {"enabled": True, "project": "nano-pi0", "group": "v0-baseline"}}
        metrics = {f"rollout/task_{i}/success_rate": 0.5 for i in range(4)}
        metrics["rollout/overall/success_rate"] = 0.5
        with patch("wandb.init") as init:
            with wandb_writer(config=config, run_id="test-run", tensorboard=None) as writer:
                writer.train.add_scalar("step/loss", 0.25, 100000)
                writer.commit()
                writer.log_evaluation(step=200, metrics=metrics)
        init.assert_called_once()
        run = init.return_value.__enter__.return_value
        run.define_metric.assert_any_call("*", step_metric="global_step")
        self.assertEqual(run.log.call_count, 2)
        run.log.assert_called_with({"global_step": 200, **metrics})
