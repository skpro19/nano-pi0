"""Scoped wall-clock probes for the synchronous training loop only."""

from contextlib import contextmanager, ExitStack
from time import perf_counter
from unittest.mock import patch

from nano_pi0 import rollout


def timed(function, *, samples, synchronize=None):
    """Record completed calls, waiting for GPU results only at inference boundaries."""
    def call(*args, **kwargs):
        start = perf_counter()
        result = function(*args, **kwargs)
        if synchronize is not None:
            synchronize()
        samples.append(perf_counter() - start)
        return result

    return call


@contextmanager
def observe_trials(*, trials, synchronize):
    """Instrument the real episode context without changing its seeds or actions."""
    open_episode = rollout.open_benchmark_episode
    restore_state = rollout._restore_benchmark_state

    @contextmanager
    def episode(**kwargs):
        start = perf_counter()
        row = {"start": start, "prepare_s": [], "inference_s": [], "step_s": [], "render_s": []}

        def restore(*args, **options):
            # Environment construction precedes restoration and observation warmup.
            row["restore_start"] = perf_counter()
            return restore_state(*args, **options)

        with patch.object(rollout, "_restore_benchmark_state", restore), open_episode(**kwargs) as live:
            ready = perf_counter()
            row["setup_s"] = row["restore_start"] - start
            row["restore_s"] = ready - row["restore_start"]
            env, _, _ = live
            # Render time is nested inside step time, including pixel readback.
            with ExitStack() as probes:
                for owner, name, key in (
                    (env, "step", "step_s"),
                    (env.sim, "render", "render_s"),
                    (rollout, "prepare_inputs", "prepare_s"),
                    (rollout, "predict_action_chunk", "inference_s"),
                ):
                    wrapper = timed(getattr(owner, name), samples=row[key],
                                    synchronize=synchronize if key == "inference_s" else None)
                    probes.enter_context(patch.object(owner, name, wrapper))
                yield live
            closing = perf_counter()
        row["close_s"] = perf_counter() - closing
        trials.append(row)

    with patch.object(rollout, "open_benchmark_episode", episode):
        yield


class Baseline:
    """Time the spans between validation, checkpoint and evaluation boundaries."""

    def __init__(self, *, synchronize, interval):
        self.synchronize = synchronize
        self.interval = interval
        self.rounds = []
        self.run_id = None

    @contextmanager
    def instrument(self, train):
        """Attach only to the dedicated benchmark process; restore bindings on exit."""
        writer = train.tensorboard_writer
        validate = train.validate
        save = train.CheckpointRun.save_step
        evaluate = train.evaluate_rollouts
        profile = self

        @contextmanager
        def start_loop(**kwargs):
            self.run_id = kwargs["run_id"]
            with writer(**kwargs) as active:
                self.synchronize()
                self.start = perf_counter()
                yield active

        def validation(**kwargs):
            self.synchronize()
            start = perf_counter()
            result = validate(**kwargs)
            self.synchronize()
            self.rounds.append({
                "warmup": not self.rounds, "start": self.start, "train_s": start - self.start,
                "validation_s": perf_counter() - start, "checkpoint_s": [], "trials": [],
            })
            return result

        def checkpoint(run, **kwargs):
            row = profile.rounds[-1]
            row["step"] = kwargs["step"]
            result = timed(save, samples=row["checkpoint_s"])(run, **kwargs)
            if kwargs["success_rate"] is not None:
                profile.start = perf_counter()
                row["interval_s"] = profile.start - row["start"]
            return result

        def evaluation(**kwargs):
            row = self.rounds[-1]
            trials = row["trials"]
            start = perf_counter()
            with observe_trials(trials=trials, synchronize=self.synchronize):
                results = evaluate(**kwargs)
            self.synchronize()
            row["rollout_s"] = perf_counter() - start
            for trial, result in zip(trials, results, strict=True):
                if len(trial["step_s"]) != result["steps"] or not trial["render_s"]:
                    raise RuntimeError("Incomplete environment measurements")
                trial.update(result)
            return results

        with ExitStack() as stack:
            stack.enter_context(patch.object(train, "tensorboard_writer", start_loop))
            stack.enter_context(patch.object(train, "validate", validation))
            stack.enter_context(patch.object(train.CheckpointRun, "save_step", checkpoint))
            stack.enter_context(patch.object(train, "evaluate_rollouts", evaluation))
            yield

    def summary(self, *, steps, trials_per_round):
        """Reject incomplete measurements and separate nested rendering from other step work."""
        if [r["step"] for r in self.rounds] != list(range(self.interval, steps + 1, self.interval)):
            raise RuntimeError("Incomplete benchmark schedule")
        rows = []
        for row in self.rounds:
            trials = row["trials"]
            if len(trials) != trials_per_round or len(row["checkpoint_s"]) != 2:
                raise RuntimeError("Incomplete benchmark interval")
            render = sum(sum(t["render_s"]) for t in trials)
            rows.append({
                "step": row["step"], "warmup": row["warmup"], "interval_s": row["interval_s"],
                "train_s": row["train_s"], "validation_s": row["validation_s"],
                "checkpoint_s": sum(row["checkpoint_s"]), "rollout_s": row["rollout_s"],
                "env_steps": sum(t["steps"] for t in trials), "render_s": render,
                "step_excluding_render_s": sum(sum(t["step_s"]) for t in trials) - render,
                "inference_s": sum(sum(t["inference_s"]) for t in trials),
                "prepare_s": sum(sum(t["prepare_s"]) for t in trials),
                **{key: sum(t[key] for t in trials) for key in ("setup_s", "restore_s", "close_s")},
            })
        return rows
