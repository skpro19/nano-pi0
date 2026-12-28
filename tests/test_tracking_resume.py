"""Mocked W&B continuation coverage without cloud access or real SDK runs."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nano_pi0.training import tracking
from nano_pi0.training.tracking import wandb_writer


class FakeRun:
    """Capture history rows and summary updates from the context manager."""

    def __init__(self, *, path="entity/project/run-id"):
        self.path = path
        self.summary = {}
        self.logged = []
        self.metrics = []

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, row):
        self.logged.append(row)


class FakeRemoteRun:
    """Serve canned cloud history rows in scan order."""

    def __init__(self, *, rows):
        self.rows = rows
        self.calls = []

    def scan_history(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.rows)


class WandbResumeTest(unittest.TestCase):
    def setUp(self):
        """Isolate outputs and replace both native W&B entry points."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(tracking, "PROJECT_ROOT", self.root))
        self.config = {"wandb": {"enabled": True, "project": "nano-pi0"}}
        self.run = FakeRun()
        self.init = self.enterContext(mock.patch("wandb.init"))
        self.init.return_value.__enter__.return_value = self.run
        self.api = self.enterContext(mock.patch("wandb.Api"))

    @staticmethod
    def resume_state(**overrides):
        state = {
            "global_step": 10,
            "rollout_pending": False,
            "best_success_rate": 0.75,
            "best_success_step": 8,
            "pending_metrics": {},
        }
        state.update(overrides)
        return state

    def test_fresh_run_unchanged(self):
        """Fresh runs keep the original init arguments and never query the cloud API."""
        with wandb_writer(config=self.config, run_id="fresh-id", tensorboard=None) as writer:
            writer.train.add_scalar("train/loss", 1.5, step=1)
            writer.commit()
        self.assertEqual(self.init.call_args.kwargs["id"], "fresh-id")
        self.assertEqual(self.init.call_args.kwargs["name"], "fresh-id")
        self.assertNotIn("resume", self.init.call_args.kwargs)
        self.api.assert_not_called()
        self.assertEqual(self.run.logged, [{"global_step": 1, "train/loss": 1.5}])
        self.assertEqual(self.run.summary, {})

    def test_resume_requires_existing_run_and_queries_cloud_step(self):
        """Native continuation preserves the ID, uses resume='must' and drops cloud duplicates."""
        remote = FakeRemoteRun(rows=[{"global_step": 7}, {"global_step": 12}])
        self.api.return_value.run.return_value = remote
        with wandb_writer(
            config=self.config,
            run_id="resume-id",
            tensorboard=None,
            resume_state=self.resume_state(global_step=10),
        ) as writer:
            self.assertEqual(writer.best_success, 0.75)
            self.assertNotIn("best_success_step", self.run.summary)
            writer.train.add_scalar("train/loss", 1.0, step=11)
            writer.commit()
            writer.train.add_scalar("train/loss", 0.9, step=13)
            writer.commit()
        self.assertEqual(self.init.call_args.kwargs["id"], "resume-id")
        self.assertEqual(self.init.call_args.kwargs["resume"], "must")
        self.api.return_value.run.assert_called_once_with("entity/project/run-id")
        self.assertEqual(
            remote.calls,
            [{"keys": ["global_step"], "use_cache": False}],
        )
        self.assertEqual(self.run.logged, [{"global_step": 13, "train/loss": 0.9}])

    def test_pending_rollout_row_restored_and_completed_once(self):
        """A pre-rollout pending row joins the resumed rollout metrics and is committed once."""
        self.api.return_value.run.return_value = FakeRemoteRun(rows=[{"global_step": 9}])
        pending = {"global_step": 10, "train/loss": 1.25, "train/grad_norm": 0.5}
        state = self.resume_state(rollout_pending=True, pending_metrics=pending)
        with wandb_writer(
            config=self.config,
            run_id="resume-id",
            tensorboard=None,
            resume_state=state,
        ) as writer:
            self.assertEqual(writer.pending, pending)
            writer.val.add_scalar("rollout/overall/success_rate", 0.8, step=10)
            writer.commit()
            writer.commit()
        self.assertEqual(
            self.run.logged,
            [{
                "global_step": 10,
                "train/loss": 1.25,
                "train/grad_norm": 0.5,
                "rollout/overall/success_rate": 0.8,
            }],
        )
        self.assertEqual(self.run.summary, {"best_success_step": 10})
        self.assertEqual(writer.best_success, 0.8)

    def test_resume_recovers_uncommitted_checkpoint_row(self):
        """Publish a checkpoint row missing from cloud history, but only once."""
        self.api.return_value.run.return_value = FakeRemoteRun(rows=[{"global_step": 7}])
        state = self.resume_state(
            rollout_pending=False,
            pending_metrics={"global_step": 10, "train/loss": 3.0},
        )
        with wandb_writer(
            config=self.config,
            run_id="resume-id",
            tensorboard=None,
            resume_state=state,
        ) as writer:
            self.assertEqual(writer.pending, state["pending_metrics"])
            writer.commit()
            writer.train.add_scalar("train/loss", 2.0, step=10)
            writer.commit()
            writer.train.add_scalar("train/loss", 1.0, step=11)
            writer.commit()
        self.assertEqual(self.run.logged, [state["pending_metrics"], {"global_step": 11, "train/loss": 1.0}])

    def test_resume_with_empty_cloud_history_and_pending_row(self):
        """A pending checkpoint row is allowed when cloud history has no global steps yet."""
        self.api.return_value.run.return_value = FakeRemoteRun(rows=[])
        state = self.resume_state(
            global_step=4,
            rollout_pending=True,
            pending_metrics={"global_step": 4, "train/loss": 2.5},
            best_success_rate=None,
            best_success_step=None,
        )
        with wandb_writer(
            config=self.config,
            run_id="resume-id",
            tensorboard=None,
            resume_state=state,
        ) as writer:
            self.assertIsNone(writer.best_success)
            self.assertEqual(self.run.summary, {})
            writer.val.add_scalar("rollout/overall/success_rate", 0.25, step=4)
            writer.commit()
        self.assertEqual(
            self.run.logged,
            [{"global_step": 4, "train/loss": 2.5, "rollout/overall/success_rate": 0.25}],
        )
        self.assertEqual(self.run.summary, {"best_success_step": 4})

    def test_restored_best_score_keeps_first_best_step(self):
        """Lower resumed scores do not replace the saved best; a new best updates summary."""
        self.api.return_value.run.return_value = FakeRemoteRun(rows=[{"global_step": 8}])
        state = self.resume_state(
            global_step=8,
            best_success_rate=0.75,
            best_success_step=8,
        )
        with wandb_writer(
            config=self.config,
            run_id="resume-id",
            tensorboard=None,
            resume_state=state,
        ) as writer:
            writer.val.add_scalar("rollout/overall/success_rate", 0.5, step=9)
            writer.commit()
            self.assertEqual(writer.best_success, 0.75)
            self.assertEqual(self.run.summary, {"best_success_step": 8})
            writer.val.add_scalar("rollout/overall/success_rate", 1.0, step=10)
            writer.commit()
        self.assertEqual(writer.best_success, 1.0)
        self.assertEqual(self.run.summary, {"best_success_step": 10})
        self.assertEqual(
            [row["global_step"] for row in self.run.logged],
            [9, 10],
        )

    def test_resume_rejects_missing_state_keys(self):
        """Incomplete resume state fails loudly before mutating writer state."""
        self.api.return_value.run.return_value = FakeRemoteRun(rows=[])
        with self.assertRaisesRegex(ValueError, "global_step"):
            with wandb_writer(
                config=self.config,
                run_id="resume-id",
                tensorboard=None,
                resume_state={"rollout_pending": False},
            ):
                pass

    def test_disabled_writer_ignores_resume_state(self):
        """Disabled W&B still yields None and never touches the SDK."""
        self.config["wandb"]["enabled"] = False
        with wandb_writer(
            config=self.config,
            run_id="resume-id",
            tensorboard=None,
            resume_state=self.resume_state(),
        ) as writer:
            self.assertIsNone(writer)
        self.init.assert_not_called()
        self.api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
