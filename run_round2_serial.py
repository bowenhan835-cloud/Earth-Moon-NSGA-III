"""Resumable serial experiments. Each run is saved atomically before the next."""
from __future__ import annotations

import gzip
import json
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import nsgacme.algorithm as algorithm
from nsgacme.io import load_scenario

OUT = ROOT / "results" / "round2_serial_20261218"
BASE = algorithm.AlgorithmConfig(
    population_size=200, generations=200, reference_divisions=18,
    crossover_scale=.9, mutation_scale=.05, crossover_decay=.001,
    mutation_decay=.001, elite_eta_max=.2, elite_eta_min=.1,
    elite_parent_eligible=True, repair_attempts=80,
    initialization_attempts=4000, extra_edge_probability=.12,
    evaluation_budget=40000, mode="proposed",
)
SENS = {
    "base": {},
    "lambda_00005": {"crossover_decay": .0005, "mutation_decay": .0005},
    "lambda_0002": {"crossover_decay": .002, "mutation_decay": .002},
    "km_0025": {"mutation_scale": .025},
    "km_010": {"mutation_scale": .10},
    "elite_low": {"elite_eta_max": .10, "elite_eta_min": .05},
    "elite_high": {"elite_eta_max": .30, "elite_eta_min": .20},
}

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)

def execute(phase, state, seed, label, config, trace=False):
    target = OUT / phase / state / f"seed_{seed}_{label}.json.gz"
    if target.exists():
        print(f"[SKIP] {target.name}", flush=True)
        return
    scenario = load_scenario(ROOT / "data" / state)
    initial = algorithm.create_initial_population(scenario, config, random.Random(seed))
    fronts = []
    original = algorithm.first_front
    def capture(population):
        front = original(population)
        fronts.append([list(i.objectives) for i in front if i.objectives is not None and i.feasible])
        return front
    if trace:
        algorithm.first_front = capture
    print(f"[START] {phase} {state} seed={seed} {label}", flush=True)
    try:
        result = algorithm.run_algorithm(scenario, config, seed=seed, initial_population=initial)
    finally:
        algorithm.first_front = original
    record = result.summary()
    if trace:
        # run_algorithm calls first_front once per generation and once at the end.
        if len(fronts) != len(result.history) + 1:
            raise RuntimeError("Unexpected front capture count")
        record["generation_fronts"] = fronts[:-1]
    record["initialization_timed"] = False
    record["trace_capture"] = trace
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=False)
    temp.replace(target)
    print(f"[DONE] {phase} {state} seed={seed} {label} runtime={result.runtime_s:.3f}s eval={result.evaluations}", flush=True)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "design.json", {
        "base": asdict(BASE), "sensitivity": SENS, "serial": True,
        "ablation": "elite_only, FSA_03..10, seeds 21..23; existing five groups retained",
        "convergence": "standard vs proposed, FSA_03..10, seeds 21..23; generation fronts captured",
        "threshold": "calibrate on FSA_01..02 base runs before inspecting validation outcomes",
    })
    for state in (f"FSA_{i:02d}" for i in range(3, 11)):
        for seed in (21, 22, 23):
            execute("ablation", state, seed, "elite_only", replace(BASE, mode="elite_only"))
    for state in ("FSA_01", "FSA_02"):
        for seed in (21, 22, 23):
            for label, overrides in SENS.items():
                execute("sensitivity", state, seed, label, replace(BASE, **overrides))
    for state in (f"FSA_{i:02d}" for i in range(3, 11)):
        for seed in (21, 22, 23):
            for label in ("standard", "proposed"):
                execute("convergence", state, seed, label, replace(BASE, mode=label), trace=True)
    print("[COMPLETE] All serial runs saved.", flush=True)

if __name__ == "__main__":
    main()
