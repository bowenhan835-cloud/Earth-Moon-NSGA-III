from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field

from .model import Individual, Scenario
from .nsga3 import environmental_select, first_front, non_dominated_sort, simplex_reference_directions
from .problem import RepairConfig, random_individual, repair_topology

VALID_MODES = {
    "nsga2",
    "ensga2",
    "rl_nsga2",
    "standard",
    "stage_only",
    "rank_only",
    "adaptive_only",
    "elite_only",
    "proposed",
}


@dataclass(frozen=True)
class AlgorithmConfig:
    population_size: int = 200
    generations: int = 200
    reference_divisions: int = 18
    crossover_scale: float = 0.9
    mutation_scale: float = 0.05
    crossover_decay: float = 0.01
    mutation_decay: float = 0.01
    normalized_stage_decay: bool = False
    rank_bias: str = "better"
    elite_eta_max: float = 0.8
    elite_eta_min: float = 0.6
    elite_parent_eligible: bool = False
    diversity_aware_elites: bool = False
    mode: str = "proposed"
    repair_attempts: int = 80
    initialization_attempts: int = 2000
    extra_edge_probability: float = 0.12
    evaluation_budget: int | None = None
    ensga_elite_fraction: float = 0.10
    rl_learning_rate: float = 0.10
    rl_discount_factor: float = 0.90
    rl_greediness: float = 0.90
    rl_reward_tolerance: float = 1.0e-6

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"unknown algorithm mode: {self.mode}")
        if self.population_size < 4 or self.generations < 1:
            raise ValueError("population_size must be >= 4 and generations must be positive")
        if self.reference_divisions < 1:
            raise ValueError("reference_divisions must be positive")
        if self.rank_bias not in {"better", "worse"}:
            raise ValueError("rank_bias must be 'better' or 'worse'")
        if self.evaluation_budget is not None and self.evaluation_budget < self.population_size:
            raise ValueError("evaluation_budget must be at least population_size")
        if not 0.0 < self.ensga_elite_fraction <= 0.5:
            raise ValueError("ensga_elite_fraction must be in (0, 0.5]")
        if not 0.0 < self.rl_learning_rate <= 1.0:
            raise ValueError("rl_learning_rate must be in (0, 1]")
        if not 0.0 <= self.rl_discount_factor <= 1.0:
            raise ValueError("rl_discount_factor must be in [0, 1]")
        if not 0.0 <= self.rl_greediness <= 1.0:
            raise ValueError("rl_greediness must be in [0, 1]")
        if self.rl_reward_tolerance < 0.0:
            raise ValueError("rl_reward_tolerance must be non-negative")


@dataclass
class GenerationRecord:
    generation: int
    evaluations: int
    feasible_count: int
    front_size: int
    best_max_delay: float | None
    best_mean_delay: float | None
    best_mean_path_nodes: float | None
    representative: tuple[float, float, float] | None
    elite_count: int
    mean_crossover_probability: float
    mean_mutation_probability: float
    elapsed_s: float
    operator_action: str | None = None
    q_state: str | None = None
    reward: float | None = None


@dataclass
class RunResult:
    scenario_id: str
    seed: int
    config: AlgorithmConfig
    final_population: list[Individual]
    final_front: list[Individual]
    history: list[GenerationRecord]
    runtime_s: float
    evaluations: int
    convergence_generation: int | None
    diagnostics: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "config": asdict(self.config),
            "runtime_s": self.runtime_s,
            "evaluations": self.evaluations,
            "convergence_generation": self.convergence_generation,
            "front_size": len(self.final_front),
            "final_front": [individual.objectives for individual in self.final_front],
            "history": [asdict(record) for record in self.history],
            "diagnostics": self.diagnostics,
        }


def _deduplicate(population: list[Individual]) -> list[Individual]:
    unique: dict[tuple[tuple[int, int], ...], Individual] = {}
    for individual in population:
        current = unique.get(individual.signature)
        if current is None or individual.constraint_violation < current.constraint_violation:
            unique[individual.signature] = individual
    return [individual.clone() for individual in unique.values()]


def create_initial_population(
    scenario: Scenario,
    config: AlgorithmConfig,
    rng: random.Random,
) -> list[Individual]:
    repair = RepairConfig(config.repair_attempts, config.extra_edge_probability)
    population: list[Individual] = []
    signatures: set[tuple[tuple[int, int], ...]] = set()
    attempts = 0
    while len(population) < config.population_size and attempts < config.initialization_attempts:
        attempts += 1
        individual = random_individual(scenario, rng, repair)
        if individual.feasible and individual.signature not in signatures:
            population.append(individual)
            signatures.add(individual.signature)
    if not population:
        raise ValueError("could not create any feasible individual for this scenario")
    while len(population) < config.population_size:
        population.append(population[len(population) % len(signatures)].clone())
    return population


def _probability(
    scale: float,
    decay: float,
    generation: int,
    total_generations: int,
    rank_zero_based: int,
    maximum_rank_zero_based: int,
    mode: str,
    normalized_stage_decay: bool = False,
    rank_bias: str = "better",
) -> float:
    # The paper defines the exponential term on the raw generation index t.
    # total_generations is retained in the helper signature for compatibility
    # and for the separate, normalized elite-quota schedule.
    stage_argument = generation / max(1, total_generations) if normalized_stage_decay else generation
    stage_factor = (
        math.exp(-decay * stage_argument)
        if mode in {"stage_only", "adaptive_only", "proposed"}
        else 1.0
    )
    if mode in {"rank_only", "adaptive_only", "proposed"}:
        # Eq. (adaptive crossover/mutation) uses one-based non-dominated
        # ranks: 1 <= r_n <= r_max.  Internally ranks are zero-based, hence
        # r_n = rank + 1 and r_max + 1 = maximum_rank + 2.
        if rank_bias == "better":
            rank_factor = 1.0 - (rank_zero_based + 1.0) / (maximum_rank_zero_based + 2.0)
        else:
            # The protected elite branch supplies exploitation; assigning
            # stronger variation to later fronts supplies exploration.
            rank_factor = (rank_zero_based + 1.0) / (maximum_rank_zero_based + 1.0)
    else:
        rank_factor = 1.0
    return min(1.0, max(0.0, scale * stage_factor * rank_factor))


def _elite_count(config: AlgorithmConfig, generation: int) -> int:
    if config.mode not in {"elite_only", "proposed"}:
        return 0
    eta = config.elite_eta_max - (
        config.elite_eta_max - config.elite_eta_min
    ) * generation / config.generations
    return max(0, min(config.population_size, round(eta * config.population_size / 2.0)))


def _select_elites(
    population: list[Individual],
    count: int,
    directions: list[tuple[float, ...]] | None = None,
    rng: random.Random | None = None,
    diversity_aware: bool = False,
) -> list[Individual]:
    if count <= 0:
        return []
    fronts, _ = non_dominated_sort(population)
    elites: list[Individual] = []
    signatures: set[tuple[tuple[int, int], ...]] = set()
    for front in fronts:
        candidates = [
            population[index]
            for index in front
            if population[index].signature not in signatures
        ]
        remaining = count - len(elites)
        if diversity_aware and len(candidates) > remaining:
            if directions is None or rng is None:
                raise ValueError("diversity-aware elite selection requires directions and rng")
            candidates = environmental_select(candidates, remaining, directions, rng)
        for individual in candidates[:remaining]:
            elites.append(individual.clone())
            signatures.add(individual.signature)
        if len(elites) == count:
            return elites
    return elites


def _tournament(population: list[Individual], rank: list[int], rng: random.Random) -> int:
    a, b = rng.sample(range(len(population)), 2)
    if rank[a] < rank[b]:
        return a
    if rank[b] < rank[a]:
        return b
    return rng.choice([a, b])


def _crossover(
    scenario: Scenario,
    parent_a: Individual,
    parent_b: Individual,
    rng: random.Random,
    repair: RepairConfig,
) -> Individual:
    union = parent_a.additional_links | parent_b.additional_links
    preferred = []
    for edge in union:
        in_a = edge in parent_a.additional_links
        in_b = edge in parent_b.additional_links
        if in_a and in_b or rng.random() < 0.5:
            preferred.append(edge)
    return repair_topology(scenario, preferred, rng, repair)


def _mutate(
    scenario: Scenario,
    individual: Individual,
    rng: random.Random,
    repair: RepairConfig,
) -> Individual:
    preferred = set(individual.additional_links)
    removable = list(preferred)
    if removable:
        remove_count = max(1, round(len(removable) * 0.08))
        for edge in rng.sample(removable, min(remove_count, len(removable))):
            preferred.remove(edge)
    available = list(scenario.candidate_links - scenario.default_links - preferred)
    if available:
        add_count = max(1, round(max(1, len(preferred)) * 0.08))
        preferred.update(rng.sample(available, min(add_count, len(available))))
    return repair_topology(scenario, preferred, rng, repair)


def _representative(front: list[Individual]) -> tuple[float, float, float] | None:
    objectives = [individual.objectives for individual in front if individual.objectives is not None]
    if not objectives:
        return None
    mins = [min(values[i] for values in objectives) for i in range(3)]
    maxs = [max(values[i] for values in objectives) for i in range(3)]
    def score(values: tuple[float, float, float]) -> float:
        total = 0.0
        for i in range(3):
            span = maxs[i] - mins[i]
            total += 0.0 if span == 0 else (values[i] - mins[i]) / span
        return total
    return min(objectives, key=score)


def _convergence_generation(history: list[GenerationRecord], window: int = 20, threshold: float = 0.01) -> int | None:
    # The paper's convergence event is defined on the generation-wise best
    # maximum-latency indicator, not on a compromise representative selected
    # from the Pareto front.
    values = [record.best_max_delay for record in history]
    for index in range(window - 1, len(values)):
        block = values[index - window + 1:index + 1]
        if any(value is None for value in block):
            continue
        numeric = [float(value) for value in block if value is not None]
        minimum = min(numeric)
        if minimum > 0 and (max(numeric) - minimum) / minimum < threshold:
            return history[index].generation
    return None


def run_algorithm(
    scenario: Scenario,
    config: AlgorithmConfig = AlgorithmConfig(),
    *,
    seed: int = 0,
    initial_population: list[Individual] | None = None,
) -> RunResult:
    if config.mode in {"nsga2", "ensga2", "rl_nsga2"}:
        from .baselines import run_nsga2_baseline

        return run_nsga2_baseline(
            scenario,
            config,
            seed=seed,
            initial_population=initial_population,
        )
    rng = random.Random(seed)
    repair = RepairConfig(config.repair_attempts, config.extra_edge_probability)
    directions = simplex_reference_directions(config.reference_divisions, 3)
    if initial_population is None:
        population = create_initial_population(scenario, config, rng)
    else:
        population = [individual.clone() for individual in initial_population]
        if len(population) != config.population_size:
            raise ValueError("initial_population size does not match AlgorithmConfig.population_size")
    evaluations = len(population)
    start = time.perf_counter()
    history: list[GenerationRecord] = []

    for generation in range(config.generations):
        if config.evaluation_budget is not None and evaluations + config.population_size > config.evaluation_budget:
            break
        fronts, rank = non_dominated_sort(population)
        maximum_rank = max(rank) if rank else 0
        wanted_elites = _elite_count(config, generation)
        elites = _select_elites(
            population,
            wanted_elites,
            directions,
            rng,
            config.diversity_aware_elites,
        )
        protected = {individual.signature for individual in elites}
        if config.elite_parent_eligible:
            # The protected clone remains unchanged in the survival branch,
            # while its source individual may still transmit information as a
            # parent.  Variation creates a new child and never mutates the
            # stored elite clone in place.
            variation_pool = list(range(len(population)))
        else:
            variation_pool = [
                i for i, individual in enumerate(population)
                if individual.signature not in protected
            ]
        if len(variation_pool) < 2:
            variation_pool = list(range(len(population)))

        offspring: list[Individual] = []
        crossover_values: list[float] = []
        mutation_values: list[float] = []
        while len(offspring) < config.population_size:
            parent_a_index = _tournament(population, rank, rng)
            parent_b_index = _tournament(population, rank, rng)
            if parent_a_index not in variation_pool:
                parent_a_index = rng.choice(variation_pool)
            if parent_b_index not in variation_pool:
                parent_b_index = rng.choice(variation_pool)
            better_rank = min(rank[parent_a_index], rank[parent_b_index])
            pc = _probability(
                config.crossover_scale,
                config.crossover_decay,
                generation,
                config.generations,
                better_rank,
                maximum_rank,
                config.mode,
                config.normalized_stage_decay,
                config.rank_bias,
            )
            pm = _probability(
                config.mutation_scale,
                config.mutation_decay,
                generation,
                config.generations,
                rank[parent_a_index],
                maximum_rank,
                config.mode,
                config.normalized_stage_decay,
                config.rank_bias,
            )
            crossover_values.append(pc)
            mutation_values.append(pm)
            if rng.random() < pc:
                child = _crossover(
                    scenario,
                    population[parent_a_index],
                    population[parent_b_index],
                    rng,
                    repair,
                )
            else:
                child = population[parent_a_index].clone()
            if rng.random() < pm:
                child = _mutate(scenario, child, rng, repair)
            if child.feasible:
                offspring.append(child)
            else:
                replacement = random_individual(scenario, rng, repair)
                if replacement.feasible:
                    offspring.append(replacement)
        evaluations += len(offspring)

        combined = _deduplicate(population + offspring)
        elite_signatures = {individual.signature for individual in elites}
        candidates = [individual for individual in combined if individual.signature not in elite_signatures]
        slots = config.population_size - len(elites)
        selected = environmental_select(candidates, slots, directions, rng) if slots else []
        population = elites + selected
        while len(population) < config.population_size:
            new_individual = random_individual(scenario, rng, repair)
            evaluations += 1
            if new_individual.feasible:
                population.append(new_individual)
        population = population[:config.population_size]

        front = first_front(population)
        feasible = [individual for individual in population if individual.feasible]
        objective_values = [individual.objectives for individual in feasible if individual.objectives]
        representative = _representative(front)
        history.append(
            GenerationRecord(
                generation=generation + 1,
                evaluations=evaluations,
                feasible_count=len(feasible),
                front_size=len(front),
                best_max_delay=min((v[0] for v in objective_values), default=None),
                best_mean_delay=min((v[1] for v in objective_values), default=None),
                best_mean_path_nodes=min((v[2] for v in objective_values), default=None),
                representative=representative,
                elite_count=len(elites),
                mean_crossover_probability=sum(crossover_values) / len(crossover_values),
                mean_mutation_probability=sum(mutation_values) / len(mutation_values),
                elapsed_s=time.perf_counter() - start,
            )
        )

    runtime = time.perf_counter() - start
    final_front = first_front(population)
    return RunResult(
        scenario_id=scenario.state_id,
        seed=seed,
        config=config,
        final_population=[individual.clone() for individual in population],
        final_front=final_front,
        history=history,
        runtime_s=runtime,
        evaluations=evaluations,
        convergence_generation=_convergence_generation(history),
    )
