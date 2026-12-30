"""Offline checks for paired bias, regret, bootstrap and decision gates."""

import json
import unittest

from nano_pi0.benchmarking import paired, paired_analysis

TASKS = [f"task_{index}" for index in range(4)]
STARTS = [f"demo_{index}" for index in range(5)]
REPEATS = (0, 1)


def _jobs(base_seed=43):
    jobs = []
    for task in TASKS:
        for trial in range(10):
            episode = STARTS[trial % len(STARTS)]
            repeat = trial // len(STARTS)
            jobs.append({
                "task": task,
                "episode": episode,
                "repeat": repeat,
                "env_seed": 1000 + base_seed + len(jobs),
                "policy_seed": 2000 + base_seed + len(jobs),
            })
    return jobs


def _cells_for(jobs, *, cell_for):
    """Split a task's (both, loss, gain, fail) counts across its ten jobs."""
    outcomes = {}
    per_task = {}
    for job in jobs:
        per_task.setdefault(job["task"], []).append(job)
    for task, task_jobs in per_task.items():
        both, loss, gain, fail = cell_for(task)
        if both + loss + gain + fail != len(task_jobs):
            raise ValueError("Cell counts must cover every trial")
        cells = (
            [(True, True)] * both
            + [(True, False)] * loss
            + [(False, True)] * gain
            + [(False, False)] * fail
        )
        for job, (sequential, batched) in zip(task_jobs, cells, strict=True):
            outcomes[(job["task"], job["episode"], job["repeat"])] = (sequential, batched)
    return outcomes


def _results(*, checkpoints, outcomes_by_checkpoint, base_seeds=(43,), tolerances=None):
    """Build minimal protocol-compatible results with paired raw trials."""
    protocol_checkpoints = [
        {
            "name": name,
            "filename": f"{name}.pt",
            "sha256": f"{index:064d}",
            "step": step,
            "run_id": "run",
        }
        for index, (name, step) in enumerate(checkpoints)
    ]
    blocks = []
    for block_index, base_seed in enumerate(base_seeds):
        for checkpoint_index, entry in enumerate(protocol_checkpoints):
            name = entry["name"]
            index = block_index * len(protocol_checkpoints) + checkpoint_index
            jobs = _jobs(base_seed=base_seed)
            outcomes = outcomes_by_checkpoint[name](jobs)
            first = "sequential" if index % 2 == 0 else "batched"
            order = [first, "batched" if first == "sequential" else "sequential"]
            trials = {}
            for method in paired.METHODS:
                method_trials = []
                for job in jobs:
                    key = (job["task"], job["episode"], job["repeat"])
                    sequential_success, batched_success = outcomes[key]
                    success = sequential_success if method == "sequential" else batched_success
                    method_trials.append({
                        **job,
                        "success": success,
                        "steps": 10 if success else 300,
                        "exit_reason": "success" if success else "step_limit",
                        "first_actions": [[0.0] * 7 for _ in range(20)],
                        "checkpoint": name,
                        "checkpoint_sha256": entry["sha256"],
                        "base_seed": base_seed,
                        "method": method,
                        "block": index,
                    })
                trials[method] = {
                    "case": "sequential" if method == "sequential" else "parallel_16",
                    "width": 1 if method == "sequential" else 16,
                    "batch_size": 1 if method == "sequential" else 16,
                    "method": method,
                    "checkpoint": name,
                    "checkpoint_sha256": entry["sha256"],
                    "checkpoint_step": entry["step"],
                    "base_seed": base_seed,
                    "order": order,
                    "block": index,
                    "status": "complete",
                    "complete": True,
                    "error": None,
                    "trials": method_trials,
                }
            blocks.append({
                "protocol_fingerprint": None,
                "block": index,
                "checkpoint": name,
                "checkpoint_sha256": entry["sha256"],
                "checkpoint_step": entry["step"],
                "base_seed": base_seed,
                "order": order,
                "cases": trials,
                "complete": True,
                "coverage_issues": [],
            })
    protocol = {
        "protocol_format": paired.PROTOCOL_FORMAT,
        "checkpoints": protocol_checkpoints,
        "blocks": [],
        "tolerances": tolerances or _tolerances(),
        "tie_rule": paired.TIE_RULE,
    }
    # Align protocol block jobs with generated blocks.
    jobs_by_seed = {seed: _jobs(base_seed=seed) for seed in base_seeds}
    for block in blocks:
        protocol["blocks"].append({
            "block": block["block"],
            "checkpoint": block["checkpoint"],
            "checkpoint_sha256": block["checkpoint_sha256"],
            "checkpoint_step": block["checkpoint_step"],
            "base_seed": block["base_seed"],
            "order": block["order"],
            "jobs": jobs_by_seed[block["base_seed"]],
        })
    protocol["fingerprint"] = paired.protocol_fingerprint(protocol=protocol)
    for block in blocks:
        block["protocol_fingerprint"] = protocol["fingerprint"]
    return {
        "protocol_fingerprint": protocol["fingerprint"],
        "protocol": protocol,
        "blocks": blocks,
        "coverage": {},
    }


def _tolerances(**overrides):
    tolerances = dict(paired.DEFAULT_TOLERANCES)
    tolerances["bootstrap_replicates"] = 60
    tolerances.update(overrides)
    return tolerances


def _uniform(cells_per_task):
    """Build an outcome function where every start has the same cell counts."""
    def outcome_for(jobs):
        return _cells_for(
            jobs,
            cell_for=lambda task: cells_per_task[task],
        )
    return outcome_for


def _identical(jobs):
    return _cells_for(jobs, cell_for=lambda task: (10, 0, 0, 0))


class AnalysisTests(unittest.TestCase):
    def test_uniform_losses_produce_macro_bias_and_gate_branch(self):
        # Each task has 10 trials: repeat 0 and repeat 1 each contribute 5 starts.
        cells = {
            "a": (5, 5, 0, 0),   # sequential 100%, batched 50%
            "b": (0, 5, 0, 5),   # sequential 50%, batched 0%
            "c": (0, 0, 0, 10),  # both 0%
        }
        checkpoints = [("a", 9200), ("b", 9800), ("c", 10000)]
        results = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={
                name: _uniform({task: cells[name] for task in TASKS})
                for name, _ in checkpoints
            },
        )
        report = paired_analysis.analyze_results(results=results)
        self.assertEqual(report["decision"], "ranking_useful_scores_biased")
        self.assertEqual(report["gates"]["mean_bias"]["status"], "fail")
        self.assertEqual(report["gates"]["checkpoint_bias"]["status"], "fail")
        self.assertEqual(report["gates"]["selection_regret"]["status"], "pass")
        self.assertEqual(report["gates"]["ranking"]["status"], "not_applicable")
        self.assertTrue(report["ranking"]["agreement"])
        self.assertAlmostEqual(report["mean_bias_pp"], -33.333333333333336)
        self.assertEqual(report["checkpoints"]["a"]["bias_pp"], -50.0)
        self.assertEqual(report["checkpoints"]["a"]["contingency"], {
            "both_success": 20,
            "sequential_only_loss": 20,
            "batched_only_gain": 0,
            "both_fail": 0,
            "pairs": 40,
        })
        self.assertEqual(report["directional_counts"], {
            "sequential_only_losses": 40,
            "batched_only_gains": 0,
        })
        json.dumps(report, allow_nan=False)

    def test_net_zero_bias_still_reports_directional_counts(self):
        gains_and_losses = {task: (0, 5, 5, 0) for task in TASKS}
        checkpoints = [("a", 9200), ("b", 9800), ("c", 10000)]
        results = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={
                name: _uniform(gains_and_losses) for name, _ in checkpoints
            },
        )
        report = paired_analysis.analyze_results(results=results)
        self.assertEqual(report["mean_bias_pp"], 0.0)
        self.assertIn(report["decision"], paired_analysis.DECISIONS)
        self.assertEqual(report["directional_counts"]["sequential_only_losses"], 20 * 3)
        self.assertEqual(report["directional_counts"]["batched_only_gains"], 20 * 3)
        self.assertTrue(any("nonsignificant" in warning.lower()
                            for warning in report["warnings"]))
        self.assertEqual(len(report["leave_one_start_out"]), 20)

    def test_no_discordance_warns_about_narrow_intervals(self):
        checkpoints = [("a", 9200), ("b", 9800), ("c", 10000)]
        results = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={name: _identical for name, _ in checkpoints},
        )
        report = paired_analysis.analyze_results(results=results)
        self.assertEqual(report["decision"], "within_tolerances")
        self.assertEqual(report["directional_counts"], {
            "sequential_only_losses": 0,
            "batched_only_gains": 0,
        })
        self.assertTrue(any("no observed success discordances" in warning.lower()
                            for warning in report["warnings"]))

    def test_selection_regret_uses_worse_batched_checkpoint(self):
        # A is always right; B is preferred by batched evaluation but weaker sequentially.
        cells = {
            "a": (10, 0, 0, 0),  # sequential 100%, batched 100%
            "b": (5, 0, 5, 0),   # sequential 50%, batched 100%
            "c": (0, 5, 0, 5),   # sequential 50%, batched 0%
        }
        by_checkpoint = {
            name: _uniform({task: cells[name] for task in TASKS})
            for name in ("a", "b", "c")
        }
        results = _results(
            checkpoints=[("a", 9200), ("b", 9800), ("c", 10000)],
            outcomes_by_checkpoint=by_checkpoint,
        )
        report = paired_analysis.analyze_results(results=results)
        self.assertEqual(report["selection"]["sequential_best"], "a")
        self.assertEqual(report["selection"]["batched_choice"], "b")
        self.assertEqual(report["selection"]["regret_pp"], 50.0)
        self.assertEqual(report["gates"]["selection_regret"]["status"], "fail")
        self.assertEqual(report["decision"], "unacceptable_bias_or_regret")

    def test_incomplete_coverage_is_not_interpreted(self):
        checkpoints = [("a", 9200)]
        results = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={"a": _identical},
        )
        results["blocks"][0]["cases"]["batched"]["trials"].pop()
        report = paired_analysis.analyze_results(results=results)
        self.assertEqual(report["decision"], "incomplete_data")
        self.assertFalse(report["coverage"]["ok"])
        self.assertTrue(any("jobs mismatch" in issue for issue in report["coverage"]["issues"]))

    def test_coverage_detects_missing_block_and_duplicate_trial(self):
        checkpoints = [("a", 9200)]
        results = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={"a": _identical},
            base_seeds=(43, 44),
        )
        results["blocks"].pop()
        coverage = paired_analysis.check_coverage(results=results)
        self.assertFalse(coverage["ok"])
        self.assertEqual(coverage["missing_blocks"], [1])
        duplicated = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={"a": _identical},
        )
        trials = duplicated["blocks"][0]["cases"]["sequential"]["trials"]
        trials[1] = dict(trials[0])
        coverage = paired_analysis.check_coverage(results=duplicated)
        self.assertFalse(coverage["ok"])
        self.assertTrue(any("duplicate" in issue for issue in coverage["issues"]))

    def test_integrity_and_provenance_errors_are_not_interpreted(self):
        results = _results(
            checkpoints=[("a", 9200)],
            outcomes_by_checkpoint={"a": _identical},
        )
        results["protocol"]["tolerances"]["mean_bias_pp"] = 50.0
        report = paired_analysis.analyze_results(results=results)
        self.assertEqual(report["decision"], "incomplete_data")
        self.assertTrue(any("fingerprint" in issue for issue in report["coverage"]["issues"]))

        swapped = _results(
            checkpoints=[("a", 9200)],
            outcomes_by_checkpoint={"a": _identical},
        )
        swapped["blocks"][0]["cases"]["batched"]["method"] = "sequential"
        coverage = paired_analysis.check_coverage(results=swapped)
        self.assertFalse(coverage["ok"])
        self.assertTrue(any("method" in issue for issue in coverage["issues"]))

        invalid_success = _results(
            checkpoints=[("a", 9200)],
            outcomes_by_checkpoint={"a": _identical},
        )
        invalid_success["blocks"][0]["cases"]["sequential"]["trials"][0]["success"] = None
        coverage = paired_analysis.check_coverage(results=invalid_success)
        self.assertFalse(coverage["ok"])
        self.assertTrue(any("boolean" in issue for issue in coverage["issues"]))

        missing_batched = _results(
            checkpoints=[("a", 9200)],
            outcomes_by_checkpoint={"a": _identical},
        )
        missing_batched["blocks"][0]["cases"]["batched"]["complete"] = False
        coverage = paired_analysis.check_coverage(results=missing_batched)
        self.assertFalse(coverage["ok"])
        self.assertEqual(coverage["paired_trials"], 0)

    def test_bootstrap_is_deterministic_and_resamples_starts(self):
        checkpoints = [("a", 9200), ("b", 9800)]
        results = _results(
            checkpoints=checkpoints,
            outcomes_by_checkpoint={
                name: _uniform({task: (0, 5, 5, 0) for task in TASKS})
                for name, _ in checkpoints
            },
        )
        first = paired_analysis.analyze_results(results=results)
        second = paired_analysis.analyze_results(results=results)
        self.assertEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(second, sort_keys=True),
        )
        self.assertEqual(first["bootstrap"]["replicates"], 60)
        self.assertEqual(
            first["bootstrap"]["units"],
            "held-out starts within tasks, then matched seed/repeat groups within starts",
        )

    def test_kendall_tau_b_and_tie_rule(self):
        self.assertEqual(
            paired_analysis.kendall_tau_b(first=[1, 2, 3], second=[1, 2, 3]),
            1.0,
        )
        self.assertEqual(
            paired_analysis.kendall_tau_b(first=[1, 2, 3], second=[3, 2, 1]),
            -1.0,
        )
        self.assertAlmostEqual(
            paired_analysis.kendall_tau_b(first=[1, 2, 2], second=[1, 1, 2]),
            0.5,
        )
        self.assertIsNone(
            paired_analysis.kendall_tau_b(first=[1, 1, 1], second=[1, 2, 3])
        )

        from fractions import Fraction

        scores = {"a": Fraction(1, 2), "b": Fraction(1, 2), "c": Fraction(1, 4)}
        steps = {"a": 9200, "b": 9800, "c": 10000}
        winner, tied = paired_analysis.choose_checkpoint(
            scores=scores,
            steps=steps,
            names=["a", "b", "c"],
        )
        self.assertEqual(winner, "b")
        self.assertEqual(tied, ["a", "b"])
        winner, _ = paired_analysis.choose_checkpoint(
            scores={"a": Fraction(1, 2), "b": Fraction(1, 2)},
            steps={"a": 9200, "b": 9200},
            names=["a", "b"],
        )
        self.assertEqual(winner, "a")

    def test_analyze_cli_requires_checksums_manifest(self):
        from scripts import analyze_paired

        with self.assertRaisesRegex(ValueError, "checksums.json"):
            analyze_paired.main(argv=["--results", "missing-results.json"])

    def test_gate_helpers_and_decision_mapping(self):
        self.assertEqual(
            paired_analysis._two_sided_gate(low=-2, high=3, tolerance=5),
            "pass",
        )
        self.assertEqual(
            paired_analysis._two_sided_gate(low=-2, high=8, tolerance=5),
            "inconclusive",
        )
        self.assertEqual(
            paired_analysis._two_sided_gate(low=6, high=9, tolerance=5),
            "fail",
        )
        self.assertEqual(
            paired_analysis._regret_gate(low=0, upper=4, tolerance=5),
            "pass",
        )
        self.assertEqual(
            paired_analysis._regret_gate(low=0, upper=8, tolerance=5),
            "inconclusive",
        )
        self.assertEqual(
            paired_analysis._regret_gate(low=6, upper=8, tolerance=5),
            "fail",
        )
        self.assertEqual(
            paired_analysis._decide(
                mean_gate="pass",
                checkpoint_gate="pass",
                regret_gate="inconclusive",
                ranking_status="not_applicable",
                ranking_applicable=False,
                ranking_agreement=False,
            ),
            "inconclusive",
        )
        self.assertEqual(
            paired_analysis._decide(
                mean_gate="fail",
                checkpoint_gate="pass",
                regret_gate="pass",
                ranking_status="not_applicable",
                ranking_applicable=False,
                ranking_agreement=True,
            ),
            "ranking_useful_scores_biased",
        )
        self.assertEqual(
            paired_analysis._decide(
                mean_gate="fail",
                checkpoint_gate="pass",
                regret_gate="pass",
                ranking_status="not_applicable",
                ranking_applicable=False,
                ranking_agreement=False,
            ),
            "unacceptable_bias_or_regret",
        )
        self.assertEqual(
            paired_analysis._decide(
                mean_gate="fail",
                checkpoint_gate="fail",
                regret_gate="inconclusive",
                ranking_status="pass",
                ranking_applicable=True,
                ranking_agreement=True,
            ),
            "unacceptable_bias_or_regret",
        )


if __name__ == "__main__":
    unittest.main()
