from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import replace
from pathlib import Path

from .algorithm import (
    AlgorithmConfig,
    GenerationRecord,
    RunResult,
    create_initial_population,
    run_algorithm,
)
from .io import load_scenario
from .metrics import hypervolume_3d, igd_plus, nondominated_points, normalize_fronts, spacing
from .model import Individual, Scenario
from .problem import RepairConfig, random_individual, repair_topology
from .statistics import describe, holm_adjust, wilcoxon_signed_rank


def serialize_individual(individual: Individual, *, compact: bool = False) -> dict[str, object]:
    payload: dict[str, object] = {
        "additional_links": [list(edge) for edge in sorted(individual.additional_links)],
        "objectives": list(individual.objectives) if individual.objectives else None,
        "constraint_violation": individual.constraint_violation,
    }
    if not compact:
        payload["routes"] = {
            f"{source},{target}": list(path)
            for (source, target), path in sorted(individual.routes.items())
        }
    return payload


def save_run(result: RunResult, path: str | Path, *, compact: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.summary()
    payload["final_front_individuals"] = [
        serialize_individual(ind, compact=compact) for ind in result.final_front
    ]
    payload["storage_format"] = "compact-v1" if compact else "full-v1"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=None if compact else 2),
        encoding="utf-8",
    )


def _load_saved_run(
    path: Path,
    *,
    scenario_id: str,
    seed: int,
    config: AlgorithmConfig,
) -> RunResult:
    payload = json.loads(path.read_text(encoding="utf-8"))
    saved_config = AlgorithmConfig(**payload["config"])
    if payload.get("scenario_id") != scenario_id:
        raise ValueError(f"resume file scenario mismatch: {path}")
    if int(payload.get("seed", -1)) != seed:
        raise ValueError(f"resume file seed mismatch: {path}")
    if saved_config != config:
        raise ValueError(f"resume file configuration mismatch: {path}")

    objective_rows = payload.get("final_front", [])
    if not objective_rows:
        raise ValueError(f"resume file has an empty final front: {path}")
    final_front: list[Individual] = []
    for row in objective_rows:
        values = tuple(float(value) for value in row)
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"resume file has invalid objectives: {path}")
        final_front.append(
            Individual(frozenset(), objectives=values, constraint_violation=0.0)
        )

    history = [GenerationRecord(**record) for record in payload.get("history", [])]
    evaluations = int(payload.get("evaluations", 0))
    if evaluations < config.population_size:
        raise ValueError(f"resume file has an invalid evaluation count: {path}")
    return RunResult(
        scenario_id=scenario_id,
        seed=seed,
        config=saved_config,
        final_population=[],
        final_front=final_front,
        history=history,
        runtime_s=float(payload["runtime_s"]),
        evaluations=evaluations,
        convergence_generation=payload.get("convergence_generation"),
        diagnostics=dict(payload.get("diagnostics", {})),
    )


def _algorithm_config(base: dict[str, object], label: str, overrides: dict[str, object]) -> AlgorithmConfig:
    values = dict(base)
    values.update(overrides)
    # A manifest label may name a parameter variant while ``mode`` selects
    # the underlying implementation.  Existing manifests remain unchanged
    # because their labels are already valid mode names.
    values["mode"] = str(overrides.get("mode", label))
    return AlgorithmConfig(**values)


def run_manifest(manifest_path: str | Path) -> list[Path]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    output_dir = root / str(manifest.get("output_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in manifest.get("seeds", [0])]
    base = dict(manifest.get("base_config", {}))
    algorithms = dict(manifest.get("algorithms", {"standard": {}, "proposed": {}}))
    resume = bool(manifest.get("resume", False))
    compact = bool(manifest.get("compact_results", False))
    written: list[Path] = []
    summary_rows: list[dict[str, object]] = []

    for scenario_value in manifest["scenario_dirs"]:
        scenario_path = (root / str(scenario_value)).resolve()
        print(f"[RUN] loading scenario={scenario_value}", flush=True)
        scenario = load_scenario(scenario_path)
        print(f"[RUN] loaded scenario={scenario.state_id} nodes={len(scenario.nodes)}", flush=True)
        scenario_runs: list[tuple[int, str, RunResult]] = []
        for seed in seeds:
            first_label = next(iter(algorithms))
            first_config = _algorithm_config(base, first_label, dict(algorithms[first_label]))
            pending_labels = [
                label
                for label, overrides in algorithms.items()
                if not (
                    resume
                    and (output_dir / scenario.state_id / label / f"seed_{seed}.json").exists()
                )
            ]
            initial: list[Individual] | None = None
            if pending_labels:
                print(f"[INIT] start scenario={scenario.state_id} seed={seed} population={first_config.population_size}", flush=True)
                init_rng = random.Random(seed)
                initial = create_initial_population(scenario, first_config, init_rng)
                print(f"[INIT] done scenario={scenario.state_id} seed={seed} population={len(initial)}", flush=True)
            run_results: list[RunResult] = []
            labels: list[str] = []
            for label, overrides in algorithms.items():
                config = _algorithm_config(base, label, dict(overrides))
                destination = output_dir / scenario.state_id / label / f"seed_{seed}.json"
                if resume and destination.exists():
                    result = _load_saved_run(
                        destination,
                        scenario_id=scenario.state_id,
                        seed=seed,
                        config=config,
                    )
                else:
                    if initial is None:
                        raise RuntimeError("initial population was not created for a pending run")
                    if config.population_size != len(initial):
                        raise ValueError("all paired algorithms must use the same population_size")
                    print(f"[ALG] start scenario={scenario.state_id} seed={seed} algorithm={label} budget={config.evaluation_budget}", flush=True)
                    result = run_algorithm(
                        scenario,
                        config,
                        seed=seed,
                        initial_population=initial,
                    )
                    print(f"[ALG] done scenario={scenario.state_id} seed={seed} algorithm={label} evaluations={result.evaluations} runtime_s={result.runtime_s:.3f}", flush=True)
                    save_run(result, destination, compact=compact)
                    written.append(destination)
                if initial is not None and config.population_size != len(initial):
                    raise ValueError("all paired algorithms must use the same population_size")
                run_results.append(result)
                labels.append(label)
                scenario_runs.append((seed, label, result))

        # Use one normalization range and one empirical reference front for
        # every algorithm and every seed of the same FSA state.  Per-seed
        # normalization would put paired repetitions on different scales and
        # invalidate aggregate HV/IGD+ comparisons.
        fronts = [
            [ind.objectives for ind in result.final_front if ind.objectives is not None]
            for _, _, result in scenario_runs
        ]
        normalized = normalize_fronts(fronts)
        reference_front: list[tuple[float, ...]] = []
        for front in normalized:
            reference_front.extend(front)
        reference_front = nondominated_points(reference_front)
        reference_point = (1.1, 1.1, 1.1)
        for (seed, label, result), front in zip(scenario_runs, normalized):
            representative = result.history[-1].representative if result.history else None
            summary_rows.append({
                "scenario": scenario.state_id,
                "seed": seed,
                "algorithm": label,
                "mode": result.config.mode,
                "front_size": len(result.final_front),
                "hypervolume": hypervolume_3d(front, reference_point),
                "igd_plus": igd_plus(front, reference_front),
                "spacing": spacing(front),
                "runtime_s": result.runtime_s,
                "evaluations": result.evaluations,
                "convergence_generation": result.convergence_generation,
                "representative_max_delay": representative[0] if representative else None,
                "representative_mean_delay": representative[1] if representative else None,
                "representative_mean_path_nodes": representative[2] if representative else None,
            })

    summary_path = output_dir / "summary.csv"
    if summary_rows:
        with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        written.append(summary_path)

        metric_names = [
            "hypervolume", "igd_plus", "spacing", "runtime_s",
            "representative_max_delay", "representative_mean_delay",
            "representative_mean_path_nodes",
        ]
        aggregate_rows: list[dict[str, object]] = []
        groups = sorted({(str(row["scenario"]), str(row["algorithm"])) for row in summary_rows})
        for scenario_id, algorithm in groups:
            rows = [row for row in summary_rows if row["scenario"] == scenario_id and row["algorithm"] == algorithm]
            for metric in metric_names:
                values = [float(row[metric]) for row in rows if row[metric] is not None]
                if not values:
                    continue
                stats = describe(values)
                aggregate_rows.append({
                    "scenario": scenario_id,
                    "algorithm": algorithm,
                    "metric": metric,
                    "n": stats.n,
                    "mean": stats.mean,
                    "standard_deviation": stats.standard_deviation,
                    "ci95_low": stats.ci95_low,
                    "ci95_high": stats.ci95_high,
                })
        aggregate_path = output_dir / "aggregate_statistics.csv"
        with aggregate_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
            writer.writeheader()
            writer.writerows(aggregate_rows)
        written.append(aggregate_path)

        pairwise_rows: list[dict[str, object]] = []
        scenarios = sorted({str(row["scenario"]) for row in summary_rows})
        for scenario_id in scenarios:
            algorithms_here = sorted({str(row["algorithm"]) for row in summary_rows if row["scenario"] == scenario_id})
            proposed_label = next((
                algorithm
                for algorithm in algorithms_here
                if any(
                    row["scenario"] == scenario_id
                    and row["algorithm"] == algorithm
                    and row["mode"] == "proposed"
                    for row in summary_rows
                )
            ), None)
            if proposed_label is None:
                continue
            for metric in metric_names:
                pending: list[dict[str, object]] = []
                p_values: list[float] = []
                proposed_by_seed = {
                    int(row["seed"]): float(row[metric])
                    for row in summary_rows
                    if row["scenario"] == scenario_id and row["algorithm"] == proposed_label and row[metric] is not None
                }
                for algorithm in algorithms_here:
                    if algorithm == proposed_label:
                        continue
                    other_by_seed = {
                        int(row["seed"]): float(row[metric])
                        for row in summary_rows
                        if row["scenario"] == scenario_id and row["algorithm"] == algorithm and row[metric] is not None
                    }
                    common = sorted(set(proposed_by_seed) & set(other_by_seed))
                    if not common:
                        continue
                    test = wilcoxon_signed_rank(
                        [proposed_by_seed[seed] for seed in common],
                        [other_by_seed[seed] for seed in common],
                    )
                    pending.append({
                        "scenario": scenario_id,
                        "metric": metric,
                        "left": proposed_label,
                        "right": algorithm,
                        "n": test.n,
                        "statistic": test.statistic,
                        "p_value": test.p_value,
                        "rank_biserial": test.rank_biserial,
                    })
                    p_values.append(test.p_value)
                for row, adjusted in zip(pending, holm_adjust(p_values)):
                    row["holm_adjusted_p"] = adjusted
                    pairwise_rows.append(row)
        if pairwise_rows:
            pairwise_path = output_dir / "paired_wilcoxon_holm.csv"
            with pairwise_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(pairwise_rows[0]))
                writer.writeheader()
                writer.writerows(pairwise_rows)
            written.append(pairwise_path)
    return written


def _repair_checkpoint_population(
    scenario: Scenario,
    population: list[Individual],
    config: AlgorithmConfig,
    seed: int,
) -> list[Individual]:
    rng = random.Random(seed)
    repair = RepairConfig(config.repair_attempts, config.extra_edge_probability)
    repaired: list[Individual] = []
    for individual in population:
        candidate = repair_topology(scenario, individual.additional_links, rng, repair)
        if candidate.feasible:
            repaired.append(candidate)
    while len(repaired) < config.population_size:
        candidate = random_individual(scenario, rng, repair)
        if candidate.feasible:
            repaired.append(candidate)
    return repaired[:config.population_size]


def run_fault_control(
    scenario: Scenario,
    config: AlgorithmConfig,
    *,
    seed: int,
    failed_nodes: list[int],
    pre_generations: int,
    post_generations: int,
) -> tuple[RunResult, RunResult, RunResult]:
    pre_config = replace(config, generations=pre_generations)
    pre_result = run_algorithm(scenario, pre_config, seed=seed)
    common_pairs = tuple(
        pair for pair in scenario.pairs if not (set(pair) & set(failed_nodes))
    )
    control_scenario = scenario.with_failed_nodes([], pair_override=common_pairs)
    fault_scenario = scenario.with_failed_nodes(failed_nodes, pair_override=common_pairs)
    post_config = replace(config, generations=post_generations)
    control_initial = _repair_checkpoint_population(
        control_scenario, pre_result.final_population, post_config, seed + 1
    )
    fault_initial = _repair_checkpoint_population(
        fault_scenario, pre_result.final_population, post_config, seed + 1
    )
    control = run_algorithm(
        control_scenario,
        post_config,
        seed=seed + 2,
        initial_population=control_initial,
    )
    fault = run_algorithm(
        fault_scenario,
        post_config,
        seed=seed + 2,
        initial_population=fault_initial,
    )
    return pre_result, control, fault
