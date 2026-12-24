from __future__ import annotations

import math
import random
import time
from collections import Counter

from .algorithm import (
    AlgorithmConfig,
    GenerationRecord,
    RunResult,
    _convergence_generation,
    _crossover,
    _mutate,
    _representative,
    create_initial_population,
)
from .model import Individual, Scenario
from .nsga2 import environmental_select_nsga2, rank_and_crowding, tournament_index
from .nsga3 import first_front
from .problem import RepairConfig, random_individual, repair_topology

RL_ACTIONS = ("none", "crossover", "mutation")
RL_STATES = ("improving", "stable", "degrading")


def _two_point_crossover(
    scenario: Scenario,
    parent_a: Individual,
    parent_b: Individual,
    rng: random.Random,
    repair: RepairConfig,
) -> Individual:
    """Two-cut segment exchange over the ordered candidate-link chromosome."""
    genes = sorted(scenario.candidate_links - scenario.default_links)
    if len(genes) < 2:
        return _crossover(scenario, parent_a, parent_b, rng, repair)
    left, right = sorted(rng.sample(range(len(genes) + 1), 2))
    if left == right:
        right = min(len(genes), left + 1)
    preferred = {
        edge
        for position, edge in enumerate(genes)
        if (
            edge in parent_b.additional_links
            if left <= position < right
            else edge in parent_a.additional_links
        )
    }
    return repair_topology(scenario, preferred, rng, repair)


def _ensga_elites(
    combined: list[Individual],
    population_size: int,
    fraction: float,
) -> list[Individual]:
    """Paper-based ENSGA-II criterion: top fraction by max and mean delay."""
    count = max(1, math.ceil(population_size * fraction))
    feasible = [individual for individual in combined if individual.feasible]
    by_max = sorted(feasible, key=lambda individual: individual.objectives[0])[:count]
    by_mean = sorted(feasible, key=lambda individual: individual.objectives[1])[:count]
    elites: list[Individual] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for individual in by_max + by_mean:
        if individual.signature in seen:
            continue
        elites.append(individual.clone())
        seen.add(individual.signature)
    return elites[:population_size]


def _select_with_ensga_elites(
    combined: list[Individual],
    config: AlgorithmConfig,
) -> tuple[list[Individual], int]:
    elites = _ensga_elites(
        combined,
        config.population_size,
        config.ensga_elite_fraction,
    )
    elite_signatures = {individual.signature for individual in elites}
    remaining = [
        individual
        for individual in combined
        if individual.signature not in elite_signatures
    ]
    selected = elites + environmental_select_nsga2(
        remaining,
        config.population_size - len(elites),
    )
    if len(selected) < config.population_size:
        selected.extend(
            environmental_select_nsga2(
                combined,
                config.population_size - len(selected),
            )
        )
    return selected[: config.population_size], len(elites)


def _relative_reward(
    before: tuple[float, float, float] | None,
    after: tuple[float, float, float] | None,
) -> float:
    if before is None or after is None:
        return 0.0
    improvements = [
        (old - new) / max(abs(old), 1.0e-12)
        for old, new in zip(before, after)
    ]
    return max(-1.0, min(1.0, sum(improvements) / len(improvements)))


def _reward_state(reward: float, tolerance: float) -> str:
    if reward > tolerance:
        return "improving"
    if reward < -tolerance:
        return "degrading"
    return "stable"


def _choose_q_action(
    q_table: dict[str, dict[str, float]],
    state: str,
    greediness: float,
    rng: random.Random,
) -> str:
    if rng.random() >= greediness:
        return rng.choice(RL_ACTIONS)
    maximum = max(q_table[state].values())
    best = [action for action in RL_ACTIONS if q_table[state][action] == maximum]
    return rng.choice(best)


def _offspring_standard(
    scenario: Scenario,
    population: list[Individual],
    config: AlgorithmConfig,
    rng: random.Random,
    repair: RepairConfig,
) -> list[Individual]:
    rank, crowding = rank_and_crowding(population)
    offspring: list[Individual] = []
    while len(offspring) < config.population_size:
        a = tournament_index(population, rank, crowding, rng)
        b = tournament_index(population, rank, crowding, rng)
        if rng.random() < config.crossover_scale:
            child = _two_point_crossover(scenario, population[a], population[b], rng, repair)
        else:
            child = population[a].clone()
        if rng.random() < config.mutation_scale:
            child = _mutate(scenario, child, rng, repair)
        if not child.feasible:
            child = random_individual(scenario, rng, repair)
        if child.feasible:
            offspring.append(child)
    return offspring


def _offspring_rl(
    scenario: Scenario,
    population: list[Individual],
    config: AlgorithmConfig,
    action: str,
    rng: random.Random,
    repair: RepairConfig,
) -> list[Individual]:
    rank, crowding = rank_and_crowding(population)
    offspring: list[Individual] = []
    while len(offspring) < config.population_size:
        a = tournament_index(population, rank, crowding, rng)
        b = tournament_index(population, rank, crowding, rng)
        if action == "crossover":
            child = _two_point_crossover(scenario, population[a], population[b], rng, repair)
        elif action == "mutation":
            child = _mutate(scenario, population[a], rng, repair)
        else:
            child = population[a].clone()
        if not child.feasible:
            child = random_individual(scenario, rng, repair)
        if child.feasible:
            offspring.append(child)
    return offspring


def run_nsga2_baseline(
    scenario: Scenario,
    config: AlgorithmConfig,
    *,
    seed: int = 0,
    initial_population: list[Individual] | None = None,
) -> RunResult:
    if config.mode not in {"nsga2", "ensga2", "rl_nsga2"}:
        raise ValueError(f"not an NSGA-II baseline mode: {config.mode}")
    rng = random.Random(seed)
    repair = RepairConfig(config.repair_attempts, config.extra_edge_probability)
    if initial_population is None:
        population = create_initial_population(scenario, config, rng)
    else:
        population = [individual.clone() for individual in initial_population]
        if len(population) != config.population_size:
            raise ValueError("initial_population size does not match AlgorithmConfig.population_size")

    evaluations = len(population)
    start = time.perf_counter()
    history: list[GenerationRecord] = []
    q_table = {
        state: {action: 0.0 for action in RL_ACTIONS}
        for state in RL_STATES
    }
    q_state = "stable"
    action_counts: Counter[str] = Counter()

    for generation in range(config.generations):
        if config.evaluation_budget is not None and evaluations + config.population_size > config.evaluation_budget:
            break
        before = _representative(first_front(population))
        action: str | None = None
        if config.mode == "rl_nsga2":
            action = _choose_q_action(q_table, q_state, config.rl_greediness, rng)
            action_counts[action] += 1
            offspring = _offspring_rl(scenario, population, config, action, rng, repair)
        else:
            offspring = _offspring_standard(scenario, population, config, rng, repair)
        evaluations += len(offspring)

        combined = population + offspring
        if config.mode == "ensga2":
            population, elite_count = _select_with_ensga_elites(combined, config)
        else:
            population = environmental_select_nsga2(combined, config.population_size)
            elite_count = 0

        front = first_front(population)
        after = _representative(front)
        reward: float | None = None
        state_used: str | None = None
        if config.mode == "rl_nsga2" and action is not None:
            reward = _relative_reward(before, after)
            next_state = _reward_state(reward, config.rl_reward_tolerance)
            old_q = q_table[q_state][action]
            target = reward + config.rl_discount_factor * max(q_table[next_state].values())
            q_table[q_state][action] = old_q + config.rl_learning_rate * (target - old_q)
            state_used = q_state
            q_state = next_state

        objective_values = [
            individual.objectives
            for individual in population
            if individual.feasible and individual.objectives is not None
        ]
        history.append(
            GenerationRecord(
                generation=generation + 1,
                evaluations=evaluations,
                feasible_count=sum(individual.feasible for individual in population),
                front_size=len(front),
                best_max_delay=min((values[0] for values in objective_values), default=None),
                best_mean_delay=min((values[1] for values in objective_values), default=None),
                best_mean_path_nodes=min((values[2] for values in objective_values), default=None),
                representative=after,
                elite_count=elite_count,
                mean_crossover_probability=(1.0 if action == "crossover" else config.crossover_scale if action is None else 0.0),
                mean_mutation_probability=(1.0 if action == "mutation" else config.mutation_scale if action is None else 0.0),
                elapsed_s=time.perf_counter() - start,
                operator_action=action,
                q_state=state_used,
                reward=reward,
            )
        )

    runtime = time.perf_counter() - start
    diagnostics: dict[str, object] = {
        "implementation": "paper_based_adapted_reimplementation",
        "shared_objectives": ["max_delay", "mean_delay", "mean_path_nodes"],
    }
    if config.mode == "ensga2":
        diagnostics.update({
            "elite_fraction_per_delay_objective": config.ensga_elite_fraction,
            "elite_objectives": ["max_delay", "mean_delay"],
        })
    if config.mode == "rl_nsga2":
        diagnostics.update({
            "q_states": list(RL_STATES),
            "q_actions": list(RL_ACTIONS),
            "q_table": q_table,
            "action_counts": dict(action_counts),
            "reward_definition": "mean relative improvement of the three representative objectives",
        })
    return RunResult(
        scenario_id=scenario.state_id,
        seed=seed,
        config=config,
        final_population=[individual.clone() for individual in population],
        final_front=first_front(population),
        history=history,
        runtime_s=runtime,
        evaluations=evaluations,
        convergence_generation=_convergence_generation(history),
        diagnostics=diagnostics,
    )
