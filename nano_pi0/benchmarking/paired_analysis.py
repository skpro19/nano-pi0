"""Analyze paired sequential and batched rollout results without reinterpreting bias."""

from collections import Counter
from fractions import Fraction
import math
import random

from nano_pi0.benchmarking import paired_core as paired

DECISIONS = (
    "incomplete_data",
    "within_tolerances",
    "ranking_useful_scores_biased",
    "unacceptable_bias_or_regret",
    "inconclusive",
)

RECOMMENDATIONS = {
    "incomplete_data": (
        "Resolve missing or duplicated pairs and data integrity errors before interpreting scores."
    ),
    "within_tolerances": (
        "Consider batched monitoring and checkpoint selection for these tasks and checkpoint range. "
        "Keep a sequential deployment check."
    ),
    "ranking_useful_scores_biased": (
        "Use batching to shortlist, then choose and report using fresh sequential trials."
    ),
    "unacceptable_bias_or_regret": (
        "Evaluate parallel simulation with individual inference first, then test individual VLM "
        "encoding with batched action decoding. Validate both on successful trajectories and "
        "measure throughput."
    ),
    "inconclusive": (
        "Increase distinct held-out starts where possible, retain immutable snapshots from more "
        "training stages and include more training runs. More noise seeds alone cannot establish "
        "generalization to new scenes."
    ),
}


def _protocol_blocks(*, protocol):
    return {block["block"]: block for block in protocol.get("blocks", [])}


def _group_structure(*, protocol):
    """Collect matched (base_seed, repeat) groups per checkpoint/task/start."""
    structures = {}
    for spec in protocol.get("blocks", []):
        checkpoint = spec.get("checkpoint")
        structure = structures.setdefault(checkpoint, {})
        for job in spec.get("jobs", []):
            key = (job.get("task"), job.get("episode"))
            groups = structure.setdefault(key, set())
            groups.add((spec.get("base_seed"), job.get("repeat")))
    return structures


def check_coverage(*, results):
    """Require one complete, unique, matched 40-trial pair per frozen protocol block."""
    issues = []
    protocol = results.get("protocol")
    if not isinstance(protocol, dict):
        return {
            "ok": False,
            "issues": ["results missing protocol"],
            "blocks_expected": 0,
            "blocks_observed": 0,
            "blocks_complete": 0,
            "missing_blocks": [],
            "extra_blocks": [],
            "paired_trials": 0,
        }
    fingerprint = None
    recomputed = paired.protocol_fingerprint(protocol=protocol)
    if protocol.get("fingerprint") != recomputed:
        issues.append("protocol fingerprint does not match its contents")
    else:
        fingerprint = protocol["fingerprint"]
    if fingerprint is not None and results.get("protocol_fingerprint") != fingerprint:
        issues.append("results protocol fingerprint does not match protocol")
    protocol_blocks = _protocol_blocks(protocol=protocol)
    if not protocol_blocks:
        issues.append("protocol contains no blocks")
    blocks = results.get("blocks", [])
    if not isinstance(blocks, list):
        issues.append("results blocks must be a list")
        blocks = []
    observed = {}
    for block in blocks:
        if not isinstance(block, dict):
            issues.append("block record is not a mapping")
            continue
        index = block.get("block")
        if index in observed:
            issues.append(f"duplicate block {index}")
        observed[index] = block
        if fingerprint is not None and block.get("protocol_fingerprint") != fingerprint:
            issues.append(f"block {index} protocol fingerprint mismatch")
    missing_blocks = sorted(set(protocol_blocks) - set(observed))
    extra_blocks = sorted(set(observed) - set(protocol_blocks))
    if missing_blocks:
        issues.append(f"missing protocol blocks: {missing_blocks}")
    if extra_blocks:
        issues.append(f"unexpected blocks: {extra_blocks}")

    structures = _group_structure(protocol=protocol)
    if len(structures) > 1:
        names = sorted(structures)
        reference = structures[names[0]]
        for name in names[1:]:
            if structures[name] != reference:
                issues.append(
                    "checkpoints do not share matched base_seed/repeat groups by start"
                )
                break

    pairs = 0
    complete_blocks = 0
    for index in sorted(set(protocol_blocks) & set(observed)):
        spec = protocol_blocks[index]
        block = observed[index]
        block_issues = paired.block_coverage_issues(protocol_block=spec, block=block)
        issues.extend(block_issues)
        arm_keys = {}
        for method in paired.METHODS:
            case = block.get("cases", {}).get(method, {})
            if not case.get("complete") or not isinstance(case.get("trials"), list):
                continue
            keys = [
                paired.trial_key(trial=trial)
                for trial in case["trials"]
                if isinstance(trial, dict)
            ]
            if len(keys) == len(set(keys)):
                arm_keys[method] = set(keys)
        if len(arm_keys) == 2:
            pairs += len(arm_keys["sequential"] & arm_keys["batched"])
        if not block_issues:
            complete_blocks += 1

    ok = not issues and complete_blocks == len(protocol_blocks) and bool(protocol_blocks)
    return {
        "ok": ok,
        "issues": issues,
        "blocks_expected": len(protocol_blocks),
        "blocks_observed": len(observed),
        "blocks_complete": complete_blocks,
        "missing_blocks": missing_blocks,
        "extra_blocks": extra_blocks,
        "paired_trials": pairs,
    }


def _empty_counts():
    return [0, 0, 0, 0]


def _add_counts(*, target, source):
    for index in range(4):
        target[index] += source[index]


def _cells_from_blocks(*, results):
    """Aggregate trial cells per checkpoint, task, start and matched seed/repeat group."""
    protocol = results["protocol"]
    protocol_blocks = _protocol_blocks(protocol=protocol)
    checkpoints = [entry["name"] for entry in protocol["checkpoints"]]
    steps = {entry["name"]: entry.get("step") for entry in protocol["checkpoints"]}
    blocks = sorted(results["blocks"], key=lambda item: item["block"])
    task_order = []
    task_starts = {}
    group_keys = {}
    for job in protocol["blocks"][0]["jobs"]:
        task = job["task"]
        if task not in task_starts:
            task_order.append(task)
            task_starts[task] = []
        if job["episode"] not in task_starts[task]:
            task_starts[task].append(job["episode"])
    for spec in protocol["blocks"]:
        for job in spec["jobs"]:
            key = (job["task"], job["episode"])
            groups = group_keys.setdefault(key, [])
            group = (spec["base_seed"], job["repeat"])
            if group not in groups:
                groups.append(group)
    cells = {}
    for checkpoint in checkpoints:
        cells[checkpoint] = {}
        for task in task_order:
            cells[checkpoint][task] = {}
            for start in task_starts[task]:
                groups = group_keys[(task, start)]
                cells[checkpoint][task][start] = {
                    group: _empty_counts() for group in groups
                }
    for block in blocks:
        spec = protocol_blocks[block["block"]]
        checkpoint = block["checkpoint"]
        sequential = {
            paired.trial_key(trial=trial): trial
            for trial in block["cases"]["sequential"]["trials"]
        }
        batched = {
            paired.trial_key(trial=trial): trial
            for trial in block["cases"]["batched"]["trials"]
        }
        for job in spec["jobs"]:
            key = paired.trial_key(trial=job)
            task = job["task"]
            start = job["episode"]
            group = (block["base_seed"], job["repeat"])
            s = sequential[key]["success"]
            b = batched[key]["success"]
            counts = cells[checkpoint][task][start][group]
            if s and b:
                counts[0] += 1
            elif s and not b:
                counts[1] += 1
            elif b and not s:
                counts[2] += 1
            else:
                counts[3] += 1
    distinct_starts = sum(len(task_starts[task]) for task in task_order)
    return {
        "cells": cells,
        "tasks": task_order,
        "task_starts": task_starts,
        "checkpoints": checkpoints,
        "steps": steps,
        "paired_trials": len(blocks) * paired.EXPECTED_TRIALS,
        "distinct_starts": distinct_starts,
    }


def _total_for_start(*, cells, checkpoint, task, start):
    counts = _empty_counts()
    for cell in cells[checkpoint][task][start].values():
        _add_counts(target=counts, source=cell)
    return counts


def _totals_from_cells(*, cells, tasks, checkpoints):
    totals = {}
    for checkpoint in checkpoints:
        totals[checkpoint] = {}
        for task in tasks:
            counts = _empty_counts()
            for start in cells[checkpoint][task]:
                _add_counts(
                    target=counts,
                    source=_total_for_start(
                        cells=cells,
                        checkpoint=checkpoint,
                        task=task,
                        start=start,
                    ),
                )
            totals[checkpoint][task] = counts
    return totals


def _contingency(*, counts):
    return {
        "both_success": counts[0],
        "sequential_only_loss": counts[1],
        "batched_only_gain": counts[2],
        "both_fail": counts[3],
        "pairs": sum(counts),
    }


def _biases_from_totals(*, totals, tasks, checkpoints):
    """Return exact Fraction bias, sequential and batched macro scores per checkpoint."""
    biases = {}
    sequential = {}
    batched = {}
    for checkpoint in checkpoints:
        task_bias = []
        task_sequential = []
        task_batched = []
        for task in tasks:
            counts = totals[checkpoint][task]
            pairs = sum(counts)
            if pairs == 0:
                raise ValueError(
                    f"No paired trials for {checkpoint} on {task} after resampling"
                )
            task_bias.append(Fraction(counts[2] - counts[1], pairs))
            task_sequential.append(Fraction(counts[0] + counts[1], pairs))
            task_batched.append(Fraction(counts[0] + counts[2], pairs))
        biases[checkpoint] = sum(task_bias, Fraction(0)) / len(tasks)
        sequential[checkpoint] = sum(task_sequential, Fraction(0)) / len(tasks)
        batched[checkpoint] = sum(task_batched, Fraction(0)) / len(tasks)
    return biases, sequential, batched


def choose_checkpoint(*, scores, steps, names):
    """Apply the predeclared tie rule: highest score, then higher step, then name."""
    if not names:
        raise ValueError("No checkpoints to choose from")
    for name in names:
        if name not in scores:
            raise ValueError(f"Missing score for checkpoint {name}")

    def rank(name):
        step = steps.get(name)
        step_value = step if isinstance(step, (int, float)) else -1
        return (-scores[name], -step_value, name)

    ordered = sorted(names, key=rank)
    winner = ordered[0]
    best = scores[winner]
    tied = sorted(name for name in names if scores[name] == best)
    return winner, tied


def _rank_table(*, scores, names):
    table = []
    for name in sorted(names, key=lambda item: (-scores[item], item)):
        rank = 1 + sum(1 for other in names if scores[other] > scores[name])
        table.append({
            "checkpoint": name,
            "score": float(scores[name]),
            "rank": rank,
        })
    return table


def kendall_tau_b(*, first, second):
    """Compute Kendall's tau-b with ties; return None when the denominator is zero."""
    if len(first) != len(second):
        raise ValueError("Kendall tau requires equal-length sequences")
    n = len(first)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    tied_first = 0
    tied_second = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = first[i] - first[j]
            dy = second[i] - second[j]
            if dx == 0 and dy == 0:
                tied_first += 1
                tied_second += 1
            elif dx == 0:
                tied_first += 1
            elif dy == 0:
                tied_second += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    total = n * (n - 1) // 2
    denominator = math.sqrt((total - tied_first) * (total - tied_second))
    if denominator == 0:
        return None
    return (concordant - discordant) / denominator


def _percentile(*, values, quantile):
    """Linear-interpolated percentile so bootstrap intervals stay deterministic."""
    if not values:
        raise ValueError("Cannot compute percentile of empty values")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _interval(*, values, confidence):
    alpha = (1 - confidence) / 2
    return [
        _percentile(values=values, quantile=alpha),
        _percentile(values=values, quantile=1 - alpha),
    ]


def _two_sided_gate(*, low, high, tolerance):
    if low >= -tolerance and high <= tolerance:
        return "pass"
    if high < -tolerance or low > tolerance:
        return "fail"
    return "inconclusive"


def _regret_gate(*, low, upper, tolerance):
    if upper <= tolerance:
        return "pass"
    if low > tolerance:
        return "fail"
    return "inconclusive"


def _decide(
    *,
    mean_gate,
    checkpoint_gate,
    regret_gate,
    ranking_status,
    ranking_applicable,
    ranking_agreement):
    """Map frozen gate statuses onto the handoff's predeclared decision branches."""
    statuses = [mean_gate, checkpoint_gate, regret_gate]
    if ranking_applicable:
        statuses.append(ranking_status)
    bias_failed = "fail" in (mean_gate, checkpoint_gate)
    if all(status == "pass" for status in statuses):
        return "within_tolerances"
    if "fail" in statuses:
        if (
            regret_gate == "pass"
            and ranking_agreement
            and ranking_status != "fail"
            and bias_failed
        ):
            return "ranking_useful_scores_biased"
        return "unacceptable_bias_or_regret"
    return "inconclusive"


def _selection_summary(*, totals, tasks, checkpoints, steps):
    biases, sequential, batched = _biases_from_totals(
        totals=totals,
        tasks=tasks,
        checkpoints=checkpoints,
    )
    sequential_best, sequential_ties = choose_checkpoint(
        scores=sequential,
        steps=steps,
        names=checkpoints,
    )
    batched_choice, batched_ties = choose_checkpoint(
        scores=batched,
        steps=steps,
        names=checkpoints,
    )
    regret = sequential[sequential_best] - sequential[batched_choice]
    return {
        "biases": biases,
        "sequential": sequential,
        "batched": batched,
        "sequential_best": sequential_best,
        "batched_choice": batched_choice,
        "sequential_ties": sequential_ties,
        "batched_ties": batched_ties,
        "regret": regret,
    }


def _leave_one_start_out(*, cells, tasks, task_starts, checkpoints, steps):
    """Recompute point estimates while dropping one held-out start at a time."""
    base_totals = _totals_from_cells(cells=cells, tasks=tasks, checkpoints=checkpoints)
    rows = []
    for task in tasks:
        for start in task_starts[task]:
            totals = {}
            for checkpoint in checkpoints:
                totals[checkpoint] = {}
                for name in tasks:
                    counts = list(base_totals[checkpoint][name])
                    if name == task:
                        dropped = _total_for_start(
                            cells=cells,
                            checkpoint=checkpoint,
                            task=task,
                            start=start,
                        )
                        counts = [counts[index] - dropped[index] for index in range(4)]
                    totals[checkpoint][name] = counts
            selection = _selection_summary(
                totals=totals,
                tasks=tasks,
                checkpoints=checkpoints,
                steps=steps,
            )
            mean_bias = sum(selection["biases"].values(), Fraction(0)) / len(checkpoints)
            rows.append({
                "task": task,
                "episode": start,
                "checkpoint_bias_pp": {
                    name: float(selection["biases"][name] * 100)
                    for name in checkpoints
                },
                "mean_bias_pp": float(mean_bias * 100),
                "selection_regret_pp": float(selection["regret"] * 100),
                "batched_choice": selection["batched_choice"],
                "sequential_best": selection["sequential_best"],
            })
    return rows


def _bootstrap(
    *,
    cells,
    tasks,
    task_starts,
    checkpoints,
    steps,
    replicates,
    seed):
    """Resample starts within tasks, then matched seed/repeat groups within starts."""
    rng = random.Random(seed)
    boot_bias = {name: [] for name in checkpoints}
    boot_mean = []
    boot_regret = []
    boot_batched_choice = Counter()
    boot_sequential_best = Counter()
    for _ in range(replicates):
        sampled = {
            checkpoint: {task: _empty_counts() for task in tasks}
            for checkpoint in checkpoints
        }
        for task in tasks:
            starts = task_starts[task]
            for _start_draw in range(len(starts)):
                start = rng.choice(starts)
                groups = list(cells[checkpoints[0]][task][start])
                for _group_draw in range(len(groups)):
                    group = rng.choice(groups)
                    for checkpoint in checkpoints:
                        cell = cells[checkpoint][task][start][group]
                        _add_counts(
                            target=sampled[checkpoint][task],
                            source=cell,
                        )
        replicate = _selection_summary(
            totals=sampled,
            tasks=tasks,
            checkpoints=checkpoints,
            steps=steps,
        )
        for name in checkpoints:
            boot_bias[name].append(float(replicate["biases"][name] * 100))
        replicate_mean = sum(replicate["biases"].values(), Fraction(0)) / len(checkpoints)
        boot_mean.append(float(replicate_mean * 100))
        boot_regret.append(float(replicate["regret"] * 100))
        boot_batched_choice[replicate["batched_choice"]] += 1
        boot_sequential_best[replicate["sequential_best"]] += 1
    return {
        "bias": boot_bias,
        "mean": boot_mean,
        "regret": boot_regret,
        "batched_choice": boot_batched_choice,
        "sequential_best": boot_sequential_best,
    }


def analyze_results(*, results):
    """Compute paired bias, selection regret, bootstrap intervals and a decision."""
    tolerances = results.get("protocol", {}).get("tolerances")
    if tolerances is None:
        tolerances = dict(paired.DEFAULT_TOLERANCES)
    coverage = check_coverage(results=results)
    if not coverage["ok"]:
        return {
            "decision": "incomplete_data",
            "recommendation": RECOMMENDATIONS["incomplete_data"],
            "coverage": coverage,
            "tolerances": tolerances,
            "protocol_fingerprint": results.get("protocol_fingerprint"),
            "notes": ["Do not interpret partial scores as missing trials failed."],
        }
    summary = _cells_from_blocks(results=results)
    cells = summary["cells"]
    tasks = summary["tasks"]
    task_starts = summary["task_starts"]
    checkpoints = summary["checkpoints"]
    steps = summary["steps"]

    totals = _totals_from_cells(cells=cells, tasks=tasks, checkpoints=checkpoints)
    point = _selection_summary(
        totals=totals,
        tasks=tasks,
        checkpoints=checkpoints,
        steps=steps,
    )
    point_bias_pp = {
        name: float(point["biases"][name] * 100) for name in checkpoints
    }
    mean_bias_point = sum(point["biases"].values(), Fraction(0)) / len(checkpoints)
    mean_bias_pp = float(mean_bias_point * 100)
    regret_point_pp = float(point["regret"] * 100)

    confidence = tolerances["confidence"]
    replicates = tolerances["bootstrap_replicates"]
    seed = tolerances["bootstrap_seed"]
    boot = _bootstrap(
        cells=cells,
        tasks=tasks,
        task_starts=task_starts,
        checkpoints=checkpoints,
        steps=steps,
        replicates=replicates,
        seed=seed,
    )
    boot_bias = boot["bias"]
    boot_mean = boot["mean"]
    boot_regret = boot["regret"]

    bias_ci = {
        name: _interval(values=boot_bias[name], confidence=confidence)
        for name in checkpoints
    }
    mean_bias_ci = _interval(values=boot_mean, confidence=confidence)
    regret_ci = _interval(values=boot_regret, confidence=confidence)
    regret_upper = _percentile(values=boot_regret, quantile=confidence)
    max_deviations = []
    for index in range(replicates):
        max_deviations.append(max(
            abs(boot_bias[name][index] - point_bias_pp[name])
            for name in checkpoints
        ))
    critical = _percentile(values=max_deviations, quantile=confidence)
    simultaneous_ci = {
        name: [point_bias_pp[name] - critical, point_bias_pp[name] + critical]
        for name in checkpoints
    }

    ordered_scores = [point["sequential"][name] for name in checkpoints]
    ordered_batched = [point["batched"][name] for name in checkpoints]
    tau_b = kendall_tau_b(first=ordered_scores, second=ordered_batched)
    ranking_agreement = (
        tau_b is not None and tau_b >= tolerances["rank_tau_b"]
    )
    ranking_applicable = len(checkpoints) >= tolerances["min_checkpoints_for_tau"]
    if ranking_applicable:
        ranking_status = "pass" if ranking_agreement else "fail"
    else:
        ranking_status = "not_applicable"
    ranking_note = (
        f"{len(checkpoints)} checkpoints give only "
        f"{len(checkpoints) * (len(checkpoints) - 1) // 2} pairwise comparisons; "
        "report exact ranks and ties, do not claim robust rank agreement"
    )

    mean_gate = _two_sided_gate(
        low=mean_bias_ci[0],
        high=mean_bias_ci[1],
        tolerance=tolerances["mean_bias_pp"],
    )
    checkpoint_statuses = {
        name: _two_sided_gate(
            low=simultaneous_ci[name][0],
            high=simultaneous_ci[name][1],
            tolerance=tolerances["checkpoint_bias_pp"],
        )
        for name in checkpoints
    }
    if all(status == "pass" for status in checkpoint_statuses.values()):
        checkpoint_gate = "pass"
    elif any(status == "fail" for status in checkpoint_statuses.values()):
        checkpoint_gate = "fail"
    else:
        checkpoint_gate = "inconclusive"
    regret_gate = _regret_gate(
        low=regret_ci[0],
        upper=regret_upper,
        tolerance=tolerances["selection_regret_pp"],
    )

    gates = {
        "coverage": {"status": "pass" if coverage["ok"] else "fail", "issues": coverage["issues"]},
        "mean_bias": {
            "status": mean_gate,
            "tolerance_pp": tolerances["mean_bias_pp"],
            "point_pp": mean_bias_pp,
            "interval_pp": mean_bias_ci,
        },
        "checkpoint_bias": {
            "status": checkpoint_gate,
            "tolerance_pp": tolerances["checkpoint_bias_pp"],
            "point_pp": point_bias_pp,
            "simultaneous_ci_pp": simultaneous_ci,
            "simultaneous_critical_pp": critical,
            "per_checkpoint_status": checkpoint_statuses,
        },
        "selection_regret": {
            "status": regret_gate,
            "tolerance_pp": tolerances["selection_regret_pp"],
            "point_pp": regret_point_pp,
            "interval_pp": regret_ci,
            "upper_95_pp": regret_upper,
        },
        "ranking": {
            "status": ranking_status,
            "tolerance_tau_b": tolerances["rank_tau_b"],
            "tau_b": tau_b,
            "agreement": ranking_agreement,
            "applicable": ranking_applicable,
            "note": ranking_note,
        },
    }

    decision = _decide(
        mean_gate=mean_gate,
        checkpoint_gate=checkpoint_gate,
        regret_gate=regret_gate,
        ranking_status=ranking_status,
        ranking_applicable=ranking_applicable,
        ranking_agreement=ranking_agreement,
    )

    checkpoints_report = {}
    directional = {"sequential_only_losses": 0, "batched_only_gains": 0}
    for name in checkpoints:
        checkpoint_totals = totals[name]
        overall = _empty_counts()
        by_task = {}
        for task in tasks:
            counts = checkpoint_totals[task]
            _add_counts(target=overall, source=counts)
            bias = Fraction(counts[2] - counts[1], sum(counts))
            by_task[task] = {
                **_contingency(counts=counts),
                "sequential_rate": float(Fraction(counts[0] + counts[1], sum(counts))),
                "batched_rate": float(Fraction(counts[0] + counts[2], sum(counts))),
                "bias_pp": float(bias * 100),
            }
        contingency = _contingency(counts=overall)
        directional["sequential_only_losses"] += contingency["sequential_only_loss"]
        directional["batched_only_gains"] += contingency["batched_only_gain"]
        checkpoints_report[name] = {
            "step": steps.get(name),
            "contingency": contingency,
            "by_task": by_task,
            "sequential_success_rate": float(point["sequential"][name]),
            "batched_success_rate": float(point["batched"][name]),
            "bias_pp": point_bias_pp[name],
            "bias_ci_pp": bias_ci[name],
            "simultaneous_ci_pp": simultaneous_ci[name],
        }

    warnings = []
    total_discordance = (
        directional["sequential_only_losses"] + directional["batched_only_gains"]
    )
    if total_discordance == 0:
        warnings.append(
            "No observed success discordances; a narrow bootstrap interval can be misleading."
        )
    if summary["distinct_starts"] <= paired.EXPECTED_TASKS * paired.STARTS_PER_TASK:
        warnings.append(
            f"Only {summary['distinct_starts']} distinct held-out starts; "
            "rollouts are not independent scenes."
        )
    if not ranking_applicable:
        warnings.append(ranking_note)
    if mean_bias_ci[0] <= 0 <= mean_bias_ci[1]:
        warnings.append("A nonsignificant difference does not prove equivalence.")

    selection = {
        "tie_rule": paired.TIE_RULE,
        "sequential_best": point["sequential_best"],
        "batched_choice": point["batched_choice"],
        "sequential_ties": point["sequential_ties"],
        "batched_ties": point["batched_ties"],
        "regret_pp": regret_point_pp,
        "regret_ci_pp": regret_ci,
        "regret_upper_95_pp": regret_upper,
        "scores": {
            "sequential": {name: float(point["sequential"][name]) for name in checkpoints},
            "batched": {name: float(point["batched"][name]) for name in checkpoints},
        },
        "bootstrap_batched_choice_counts": dict(boot["batched_choice"]),
        "bootstrap_sequential_best_counts": dict(boot["sequential_best"]),
    }
    ranking = {
        "tau_b": tau_b,
        "agreement": ranking_agreement,
        "applicable": ranking_applicable,
        "note": ranking_note,
        "sequential_ranking": _rank_table(scores=point["sequential"], names=checkpoints),
        "batched_ranking": _rank_table(scores=point["batched"], names=checkpoints),
    }
    return {
        "decision": decision,
        "recommendation": RECOMMENDATIONS[decision],
        "coverage": coverage,
        "protocol_fingerprint": results.get("protocol_fingerprint"),
        "tolerances": tolerances,
        "checkpoints": checkpoints_report,
        "mean_bias_pp": mean_bias_pp,
        "mean_bias_ci_pp": mean_bias_ci,
        "directional_counts": directional,
        "selection": selection,
        "ranking": ranking,
        "gates": gates,
        "leave_one_start_out": _leave_one_start_out(
            cells=cells,
            tasks=tasks,
            task_starts=task_starts,
            checkpoints=checkpoints,
            steps=steps,
        ),
        "bootstrap": {
            "replicates": replicates,
            "seed": seed,
            "confidence": confidence,
            "units": "held-out starts within tasks, then matched seed/repeat groups within starts",
        },
        "notes": [
            "Bias is batched success rate minus sequential success rate in percentage points.",
            "Tasks are macro-averaged equally; directional counts are reported even at zero net bias.",
            "Saved checkpoint scores are provenance only; these results use fresh paired trials.",
        ],
        "warnings": warnings,
    }
