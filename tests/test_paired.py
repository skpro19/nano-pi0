"""Offline checks for the frozen paired rollout protocol and runner."""

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from nano_pi0 import rollout
from nano_pi0.benchmarking import inputs, paired, paired_analysis, scaling
from nano_pi0.training.rollout import _trial_seed

TASKS = [f"task_{index}" for index in range(4)]


def _metadata(**overrides):
    metadata = {
        "commit": "c" * 40,
        "gpu": "GPU-0",
        "torch": "2.14.0",
        "cuda": "12.6",
        "manifest_sha256": "m" * 64,
        "source_sha256": "s" * 64,
    }
    metadata.update(overrides)
    return metadata


def _state():
    validation = [
        [task, f"demo_{start}"]
        for task in TASKS
        for start in range(5)
    ]
    return {
        "run_id": "run",
        "global_step": 9200,
        "config": {
            "dataset": {"root": "datasets/libero_spatial", "tasks": TASKS},
            "model": {"action_chunk_size": 50},
            "rollout": {
                "enabled": True,
                "num_evaluations": 20,
                "reuse_vlm": False,
                "trials_per_task": 10,
                "max_env_steps": 300,
                "execute_action_steps": 20,
                "num_action_steps": 10,
                "seed": 42,
            },
        },
        "episode_split": {
            "train": [],
            "validation": validation,
            "fingerprint": "split",
        },
    }


def _checkpoint(tmp, *, name="best.pt", content=b"checkpoint-bytes"):
    path = Path(tmp) / name
    path.write_bytes(content)
    return {
        "name": name.replace(".pt", ""),
        "path": str(path),
        "filename": name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "step": 9200,
        "run_id": "run",
    }


def _case(*, block, width, jobs, batch_log, successes, tag=""):
    method = "sequential" if width == 1 else "batched"
    trials = []
    for index, job in enumerate(jobs):
        if batch_log is not None:
            batch_log.append({
                "call": len(batch_log),
                "batch_size": 1,
                "job_indices": [index],
            })
        success = index < successes
        trials.append({
            **job,
            "success": success,
            "steps": 10 if success else 300,
            "exit_reason": "success" if success else "step_limit",
            "first_actions": [[0.0] * 7 for _ in range(20)],
        })
    return {
        "block": block,
        "case": method,
        "width": width,
        "mode": "sequential" if width == 1 else "parallel",
        "batch_size": 1 if width == 1 else paired.TREATMENT_BATCH_SIZE,
        "status": "complete",
        "complete": True,
        "error": None,
        "elapsed_s": 10.0,
        "env_steps": sum(trial["steps"] for trial in trials),
        "throughput_steps_per_s": 1.0,
        "successes": successes,
        "success_rate": successes / len(trials),
        "zero_successes": successes == 0,
        "trials": trials,
        "resources": {},
        "samples": [],
        "comparison": None,
        "tag": tag,
    }


class PairedProtocolTests(unittest.TestCase):
    def test_schedule_jobs_is_frozen_and_does_not_mutate_checkpoint_config(self):
        state = _state()
        original = json.loads(json.dumps(state))
        config, jobs = paired.schedule_jobs(state=state, base_seed=43)
        self.assertEqual(state, original)
        self.assertEqual(config["rollout"]["seed"], 43)
        self.assertEqual(len(jobs), 40)
        self.assertEqual(len({paired.trial_key(trial=job) for job in jobs}), 40)
        for job in jobs:
            self.assertEqual(
                job["env_seed"],
                _trial_seed(base_seed=43, task=job["task"], episode=job["episode"],
                            repeat=0, stream="env"),
            )
            self.assertEqual(
                job["policy_seed"],
                _trial_seed(base_seed=43, task=job["task"], episode=job["episode"],
                            repeat=job["repeat"], stream="policy"),
            )
        _, other = paired.schedule_jobs(state=state, base_seed=44)
        self.assertNotEqual(
            [job["policy_seed"] for job in jobs],
            [job["policy_seed"] for job in other],
        )

    def test_schedule_rejects_wrong_workload_shape(self):
        state = _state()
        state["config"]["model"]["action_chunk_size"] = 10
        with self.assertRaisesRegex(ValueError, "50-action"):
            paired.schedule_jobs(state=state, base_seed=43)
        state = _state()
        state["config"]["rollout"]["num_action_steps"] = 5
        with self.assertRaisesRegex(ValueError, "refinement steps"):
            paired.schedule_jobs(state=state, base_seed=43)
        state = _state()
        state["episode_split"]["validation"] = state["episode_split"]["validation"][:16]
        with self.assertRaisesRegex(ValueError, "held-out episodes|Expected 4|starts"):
            paired.schedule_jobs(state=state, base_seed=43)

    def test_protocol_freezes_order_seeds_jobs_and_tolerances(self):
        with TemporaryDirectory() as root:
            first = _checkpoint(tmp=root, name="best.pt")
            second = _checkpoint(tmp=root, name="latest.pt", content=b"other-bytes")
            with patch.object(paired, "read_checkpoint", return_value=_state()):
                protocol = paired.build_protocol(
                    checkpoints=[first, second],
                    base_seeds=(43, 44),
                    block_order_seed=0,
                )
                self.assertEqual(
                    protocol["fingerprint"],
                    paired.protocol_fingerprint(protocol=protocol),
                )
                self.assertEqual(len(protocol["blocks"]), 4)
                pairs = {
                    (block["checkpoint"], block["base_seed"])
                    for block in protocol["blocks"]
                }
                self.assertEqual(pairs, {
                    (name, seed)
                    for name in ("best", "latest")
                    for seed in (43, 44)
                })
                # Blocks are shuffled deterministically and method order counterbalanced.
                for index, block in enumerate(protocol["blocks"]):
                    expected_first = "sequential" if index % 2 == 0 else "batched"
                    self.assertEqual(block["order"][0], expected_first)
                    self.assertEqual(set(block["order"]), {"sequential", "batched"})
                    self.assertEqual(len(block["jobs"]), 40)
                    self.assertEqual(
                        set(block["jobs"][0]),
                        {"task", "episode", "repeat", "env_seed", "policy_seed"},
                    )
                repeated = paired.build_protocol(
                    checkpoints=[first, second],
                    base_seeds=(43, 44),
                    block_order_seed=0,
                )
                self.assertEqual(repeated["fingerprint"], protocol["fingerprint"])
                self.assertEqual(protocol["tolerances"], paired.DEFAULT_TOLERANCES)
                self.assertEqual(
                    protocol["tolerances_status"],
                    "proposed_from_planning_not_approved",
                )

    def test_protocol_rejects_hash_mismatch_and_bad_tolerances(self):
        with TemporaryDirectory() as root:
            first = _checkpoint(tmp=root)
            first["sha256"] = "0" * 64
            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
            ):
                paired.build_protocol(checkpoints=[first])
        tolerances = dict(paired.DEFAULT_TOLERANCES)
        tolerances["unexpected"] = 1
        with self.assertRaisesRegex(ValueError, "Tolerance keys"):
            paired._resolve_tolerances(tolerances=tolerances)
        tolerances = dict(paired.DEFAULT_TOLERANCES)
        tolerances["mean_bias_pp"] = -1
        with self.assertRaisesRegex(ValueError, "positive finite"):
            paired._resolve_tolerances(tolerances=tolerances)


class PairedRunnerTests(unittest.TestCase):
    def _protocol(self, root, *, seeds=(43,)):
        first = _checkpoint(tmp=root, name="best.pt")
        with patch.object(paired, "read_checkpoint", return_value=_state()):
            return paired.build_protocol(checkpoints=[first], base_seeds=seeds)

    def test_run_paired_writes_atomic_raw_records_checksums_and_resumes(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root, seeds=(43, 44))
            calls = []

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                calls.append((block, width))
                successes = 5 if width == 1 else 4
                return _case(block=block, width=width, jobs=jobs,
                             batch_log=batch_log, successes=successes)

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                results = paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(test=True),
                )
                self.assertEqual(results["status"], "complete")
                self.assertTrue(results["coverage"]["ok"])
                self.assertEqual(results["coverage"]["blocks_complete"], 2)
                self.assertEqual(results["coverage"]["pairs"], 80)
                self.assertEqual(results["metadata"]["test"], True)
                self.assertIn("finished", results["metadata"])
                self.assertEqual(calls, [(0, 1), (0, 16), (1, 16), (1, 1)])

                first_block = results["blocks"][0]
                self.assertEqual(first_block["execution"], _metadata(test=True))
                self.assertEqual(first_block["cases"]["sequential"]["method"], "sequential")
                self.assertEqual(first_block["cases"]["batched"]["method"], "batched")
                self.assertTrue(first_block["cases"]["batched"]["batch_log"])
                trial = first_block["cases"]["sequential"]["trials"][0]
                self.assertEqual(trial["checkpoint"], "best")
                self.assertEqual(trial["base_seed"], first_block["base_seed"])
                self.assertEqual(trial["method"], "sequential")
                self.assertEqual(trial["block"], 0)

                protocol_path = Path(output) / "protocol.json"
                self.assertTrue(protocol_path.exists())
                self.assertEqual(
                    json.loads(protocol_path.read_text(encoding="utf-8"))["fingerprint"],
                    protocol["fingerprint"],
                )
                checksums = json.loads(
                    (Path(output) / "checksums.json").read_text(encoding="utf-8")
                )
                for relative, expected in checksums["files"].items():
                    self.assertEqual(
                        inputs.file_sha256(path=Path(output) / relative),
                        expected,
                    )
                progress = (Path(output) / "progress.jsonl").read_text(encoding="utf-8")
                labels = [json.loads(line)["label"] for line in progress.splitlines()]
                self.assertIn("block_complete", labels)
                self.assertIn("results_written", labels)
                json.dumps(results, allow_nan=False)

                count_after_first = len(calls)
                resumed = paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
                self.assertEqual(len(calls), count_after_first)
                self.assertEqual(resumed["status"], "complete")
                self.assertEqual(resumed["protocol_fingerprint"], protocol["fingerprint"])
                self.assertEqual(resumed["blocks"][0]["execution"], _metadata(test=True))

                from scripts import analyze_paired

                report_path = Path(output) / "analysis.json"
                self.assertEqual(
                    analyze_paired.main(argv=[
                        "--results", str(Path(output) / "results.json"),
                        "--output", str(report_path),
                    ]),
                    0,
                )
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertIn(report["decision"], paired_analysis.DECISIONS)

                with self.assertRaisesRegex(ValueError, "does not match this frozen protocol"):
                    changed = json.loads(json.dumps(protocol))
                    changed["tolerances"]["mean_bias_pp"] = 1.0
                    changed["fingerprint"] = paired.protocol_fingerprint(protocol=changed)
                    paired.save_protocol(protocol=changed, output_dir=output)

    def test_run_paired_reports_incomplete_block_as_missing_pairs(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                if width == 1:
                    return _case(block=block, width=width, jobs=jobs,
                                 batch_log=batch_log, successes=5)
                return {
                    "block": block,
                    "case": "parallel_16",
                    "width": width,
                    "mode": "parallel",
                    "batch_size": 16,
                    "status": "error",
                    "complete": False,
                    "error": "worker failed to start",
                    "elapsed_s": 0.5,
                    "env_steps": None,
                    "throughput_steps_per_s": None,
                    "successes": None,
                    "success_rate": None,
                    "zero_successes": None,
                    "trials": [],
                    "resources": {},
                    "samples": [],
                    "comparison": None,
                }

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                results = paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
            self.assertEqual(results["status"], "incomplete")
            self.assertFalse(results["coverage"]["ok"])
            self.assertTrue(results["blocks"][0]["coverage_issues"])
            self.assertIn("worker failed to start", results["blocks"][0]["coverage_issues"][0])

    def test_incomplete_block_is_rerun_on_resume(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)
            calls = []

            def failing_case(*, block, width, config, policy, jobs, batch_log=None):
                calls.append(width)
                if width == 1:
                    return _case(block=block, width=width, jobs=jobs,
                                 batch_log=batch_log, successes=5)
                return {
                    "block": block,
                    "case": "parallel_16",
                    "width": width,
                    "mode": "parallel",
                    "batch_size": 16,
                    "status": "error",
                    "complete": False,
                    "error": "worker failed",
                    "elapsed_s": 0.5,
                    "env_steps": None,
                    "throughput_steps_per_s": None,
                    "successes": None,
                    "success_rate": None,
                    "zero_successes": None,
                    "trials": [],
                    "resources": {},
                    "samples": [],
                    "comparison": None,
                }

            def working_case(*, block, width, config, policy, jobs, batch_log=None):
                calls.append(width)
                return _case(block=block, width=width, jobs=jobs,
                             batch_log=batch_log, successes=5 if width == 1 else 4)

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=failing_case),
            ):
                first = paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
            self.assertEqual(first["status"], "incomplete")
            self.assertEqual(calls, [1, 16])

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=working_case),
            ):
                second = paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
            self.assertEqual(second["status"], "complete")
            self.assertEqual(calls, [1, 16, 1, 16])
            self.assertTrue(second["coverage"]["ok"])

    def test_resume_rejects_tampered_saved_block(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                return _case(block=block, width=width, jobs=jobs,
                             batch_log=batch_log, successes=5)

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
            block_path = Path(output) / "blocks" / "block-00.json"
            block = json.loads(block_path.read_text(encoding="utf-8"))
            trial = block["cases"]["sequential"]["trials"][0]
            trial["success"] = not trial["success"]
            block_path.write_text(json.dumps(block), encoding="utf-8")
            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
                self.assertRaisesRegex(ValueError, "Checksum mismatch"),
            ):
                paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )

    def test_save_protocol_rejects_edited_existing_protocol(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)
            path = paired.save_protocol(protocol=protocol, output_dir=output)
            edited = json.loads(path.read_text(encoding="utf-8"))
            edited["tolerances"]["mean_bias_pp"] = 99.0
            path.write_text(json.dumps(edited), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match its contents"):
                paired.save_protocol(protocol=protocol, output_dir=output)

    def test_interrupted_block_checksum_commit_is_rerun(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)
            calls = []

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                calls.append(width)
                return _case(block=block, width=width, jobs=jobs,
                             batch_log=batch_log, successes=5)

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
                self.assertEqual(len(calls), 2)
                checksums_path = Path(output) / "block_checksums.json"
                checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
                checksums["files"].clear()
                checksums_path.write_text(json.dumps(checksums), encoding="utf-8")
                resumed = paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
            self.assertEqual(resumed["status"], "complete")
            self.assertEqual(len(calls), 4)

    def test_resume_rejects_block_without_execution_provenance(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                return _case(block=block, width=width, jobs=jobs,
                             batch_log=batch_log, successes=5)

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(),
                )
                # Removing provenance while updating its committed digest is still rejected.
                block_path = Path(output) / "blocks" / "block-00.json"
                block = json.loads(block_path.read_text(encoding="utf-8"))
                block.pop("execution")
                block_path.write_text(json.dumps(block), encoding="utf-8")
                checksum_path = Path(output) / "block_checksums.json"
                checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
                checksums["files"]["blocks/block-00.json"] = inputs.file_sha256(path=block_path)
                checksum_path.write_text(json.dumps(checksums), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "missing execution provenance"):
                    paired.run_paired(
                        protocol=protocol,
                        directory=root,
                        output_dir=output,
                        warmup=False,
                        metadata=_metadata(),
                    )

    def test_resume_rejects_changed_execution_environment(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                return _case(block=block, width=width, jobs=jobs,
                             batch_log=batch_log, successes=5)

            with (
                patch.object(paired, "read_checkpoint", return_value=_state()),
                patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                paired.run_paired(
                    protocol=protocol,
                    directory=root,
                    output_dir=output,
                    warmup=False,
                    metadata=_metadata(gpu="A"),
                )
                with self.assertRaisesRegex(ValueError, "Resume environment gpu"):
                    paired.run_paired(
                        protocol=protocol,
                        directory=root,
                        output_dir=output,
                        warmup=False,
                        metadata=_metadata(gpu="B"),
                    )

    def test_run_paired_rejects_changed_checkpoint_bytes(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as output:
            protocol = self._protocol(root)
            (Path(root) / "best.pt").write_bytes(b"changed")
            with patch.object(paired, "read_checkpoint", return_value=_state()):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    paired.run_paired(
                        protocol=protocol,
                        directory=root,
                        output_dir=output,
                        warmup=False,
                        metadata=_metadata(),
                    )


class BatchLogTests(unittest.TestCase):
    def test_parallel_batch_log_records_slot_membership(self):
        jobs = [
            {
                "task": "fake",
                "episode": str(index),
                "demo_file": "fake.h5",
                "repeat": 0,
                "env_seed": 100 + index,
                "policy_seed": 200 + index,
            }
            for index in range(2)
        ]
        slots = [Mock(), Mock()]
        slots[0].recv.side_effect = [("inputs", 0), ("done", (True, 1, "success"))]
        slots[1].recv.side_effect = [("inputs", 1), ("done", (False, 300, "step_limit"))]

        def predict(*, policy, batch, action_steps, num_action_steps):
            self.assertEqual(num_action_steps, 10)
            return np.array([np.full((action_steps, 2), payload, dtype=np.float32) for payload, _ in batch])

        batch_log = []
        with (
            patch.object(scaling.rollout_parallel, "_workers", return_value=nullcontext(slots)),
            patch.object(scaling.rollout_parallel, "_predict", side_effect=predict),
        ):
            results = scaling.rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings={"execute_action_steps": 20, "max_env_steps": 300, "num_action_steps": 10},
                width=2,
                batch_size=2,
                capture_first=True,
                batch_log=batch_log,
            )
        self.assertEqual(len(results), 2)
        self.assertEqual(batch_log, [{"call": 0, "batch_size": 2, "job_indices": [0, 1]}])

    def test_sequential_batch_log_records_each_job_call(self):
        jobs = [
            {
                "task": "fake",
                "episode": str(index),
                "demo_file": "fake.h5",
                "repeat": 0,
                "env_seed": 100 + index,
                "policy_seed": 200 + index,
            }
            for index in range(3)
        ]
        settings = {
            "execute_action_steps": 20,
            "max_env_steps": 300,
            "num_action_steps": 10,
        }

        def fake_predict(*, policy, **kwargs):
            return np.ones((1, 20, 7))

        def fake_run_episode(*, env, **kwargs):
            rollout.predict_action_chunk(policy={"index": env}, num_action_steps=10)
            rollout.predict_action_chunk(policy={"index": env}, num_action_steps=10)
            return False, 300, "step_limit"

        def fake_sequential(*, policy, jobs, settings):
            results = []
            for index, job in enumerate(jobs):
                success, steps, reason = rollout.run_episode(
                    env=index,
                    instruction="fake",
                    obs={},
                    policy=policy,
                    num_action_steps=settings["num_action_steps"],
                )
                results.append({
                    **job,
                    "success": success,
                    "steps": steps,
                    "exit_reason": reason,
                })
            return results

        batch_log = []
        with (
            patch.object(rollout, "predict_action_chunk", fake_predict),
            patch.object(rollout, "run_episode", fake_run_episode),
            patch.object(scaling, "sequential", fake_sequential),
        ):
            scaling._run_sequential(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=settings,
                batch_log=batch_log,
            )
        self.assertEqual(len(batch_log), 6)
        self.assertEqual(
            [entry["job_indices"][0] for entry in batch_log],
            [0, 0, 1, 1, 2, 2],
        )
        self.assertTrue(all(entry["batch_size"] == 1 for entry in batch_log))


class ScriptArgumentTests(unittest.TestCase):
    def test_parsers_expose_frozen_inputs(self):
        from scripts import analyze_paired, benchmark_paired, checkpoint_inputs

        pin_args = checkpoint_inputs.parse_args(argv=[
            "pin", "--checkpoint", "best=best.pt", "--output", "manifest.json",
        ])
        self.assertEqual(pin_args.command, "pin")
        verify_args = checkpoint_inputs.parse_args(argv=[
            "verify", "--manifest", "m.json", "--directory", "inputs",
        ])
        self.assertEqual(verify_args.directory, Path("inputs"))
        benchmark_args = benchmark_paired.parse_args(argv=[
            "--manifest", "m.json", "--directory", "inputs", "--output", "out",
            "--protocol-only",
        ])
        self.assertEqual(benchmark_args.base_seeds, list(paired.BASE_SEEDS))
        self.assertTrue(benchmark_args.protocol_only)
        analyze_args = analyze_paired.parse_args(argv=["--results", "results.json"])
        self.assertEqual(analyze_args.results, Path("results.json"))


if __name__ == "__main__":
    unittest.main()
