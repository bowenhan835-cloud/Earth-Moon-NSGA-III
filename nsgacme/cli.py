from __future__ import annotations

import argparse
import json
from pathlib import Path

from .algorithm import AlgorithmConfig, run_algorithm
from .experiment import run_fault_control, run_manifest, save_run
from .io import load_scenario
from .problem import validate_scenario_feasibility


def _load_config(path: str | None, mode: str | None = None) -> AlgorithmConfig:
    values: dict[str, object] = {}
    if path:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    if mode:
        values["mode"] = mode
    return AlgorithmConfig(**values)


def command_validate(args: argparse.Namespace) -> None:
    scenario = load_scenario(args.scenario)
    example = validate_scenario_feasibility(scenario, args.seed)
    print(json.dumps({
        "state_id": scenario.state_id,
        "nodes": len(scenario.nodes),
        "earth_nodes": len(scenario.earth_nodes),
        "lunar_nodes": len(scenario.lunar_nodes),
        "pairs": len(scenario.pairs),
        "candidate_links": len(scenario.candidate_links),
        "default_links": len(scenario.default_links),
        "example_objectives": example.objectives,
        "max_degree": max(scenario.degree_map(scenario.default_links | example.additional_links)),
    }, ensure_ascii=False, indent=2))


def command_run(args: argparse.Namespace) -> None:
    scenario = load_scenario(args.scenario)
    config = _load_config(args.config, args.mode)
    result = run_algorithm(scenario, config, seed=args.seed)
    save_run(result, args.output)
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


def command_manifest(args: argparse.Namespace) -> None:
    paths = run_manifest(args.manifest)
    for path in paths:
        print(path)


def command_fault(args: argparse.Namespace) -> None:
    scenario = load_scenario(args.scenario)
    config = _load_config(args.config, args.mode)
    failed = [int(value) for value in args.failed_nodes.split(",") if value.strip()]
    pre, control, fault = run_fault_control(
        scenario,
        config,
        seed=args.seed,
        failed_nodes=failed,
        pre_generations=args.pre_generations,
        post_generations=args.post_generations,
    )
    output = Path(args.output)
    save_run(pre, output / "pre_fault.json")
    save_run(control, output / "no_fault_control.json")
    save_run(fault, output / "fault_reoptimization.json")
    print(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NSGACME-III Earth-Moon path allocation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate a scenario and find one feasible allocation")
    validate.add_argument("--scenario", required=True)
    validate.add_argument("--seed", type=int, default=0)
    validate.set_defaults(func=command_validate)

    run = subparsers.add_parser("run", help="run one algorithm on one FSA state")
    run.add_argument("--scenario", required=True)
    run.add_argument("--config")
    run.add_argument("--mode", choices=sorted({
        "nsga2", "ensga2", "rl_nsga2",
        "standard", "stage_only", "rank_only", "adaptive_only", "elite_only", "proposed",
    }))
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--output", required=True)
    run.set_defaults(func=command_run)

    manifest = subparsers.add_parser("manifest", help="run paired algorithms, FSA states and seeds")
    manifest.add_argument("--manifest", required=True)
    manifest.set_defaults(func=command_manifest)

    fault = subparsers.add_parser("fault", help="run no-fault control and fault re-optimization")
    fault.add_argument("--scenario", required=True)
    fault.add_argument("--config")
    fault.add_argument("--mode", default="proposed")
    fault.add_argument("--seed", type=int, default=0)
    fault.add_argument("--failed-nodes", required=True, help="comma-separated zero-based node indices")
    fault.add_argument("--pre-generations", type=int, default=10)
    fault.add_argument("--post-generations", type=int, default=20)
    fault.add_argument("--output", required=True)
    fault.set_defaults(func=command_fault)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
