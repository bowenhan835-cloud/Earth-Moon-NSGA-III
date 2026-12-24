from __future__ import annotations

import math
import random

from .model import Individual
from .nsga3 import non_dominated_sort, objective_vector


def crowding_distances(
    population: list[Individual],
    front: list[int],
) -> dict[int, float]:
    """Return the canonical NSGA-II crowding distance for one front."""
    distances = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: math.inf for index in front}
    objective_count = 3
    for objective in range(objective_count):
        ordered = sorted(front, key=lambda index: objective_vector(population[index])[objective])
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf
        low = objective_vector(population[ordered[0]])[objective]
        high = objective_vector(population[ordered[-1]])[objective]
        if high <= low:
            continue
        for position in range(1, len(ordered) - 1):
            if math.isinf(distances[ordered[position]]):
                continue
            previous_value = objective_vector(population[ordered[position - 1]])[objective]
            next_value = objective_vector(population[ordered[position + 1]])[objective]
            distances[ordered[position]] += (next_value - previous_value) / (high - low)
    return distances


def rank_and_crowding(
    population: list[Individual],
) -> tuple[list[int], list[float]]:
    fronts, rank = non_dominated_sort(population)
    crowding = [0.0] * len(population)
    for front in fronts:
        distances = crowding_distances(population, front)
        for index, value in distances.items():
            crowding[index] = value
    return rank, crowding


def tournament_index(
    population: list[Individual],
    rank: list[int],
    crowding: list[float],
    rng: random.Random,
) -> int:
    a, b = rng.sample(range(len(population)), 2)
    if rank[a] != rank[b]:
        return a if rank[a] < rank[b] else b
    if crowding[a] != crowding[b]:
        return a if crowding[a] > crowding[b] else b
    return rng.choice([a, b])


def environmental_select_nsga2(
    population: list[Individual],
    target_size: int,
) -> list[Individual]:
    if target_size <= 0:
        return []
    if len(population) <= target_size:
        return [individual.clone() for individual in population]
    fronts, _ = non_dominated_sort(population)
    selected: list[int] = []
    for front in fronts:
        if len(selected) + len(front) <= target_size:
            selected.extend(front)
            continue
        distances = crowding_distances(population, front)
        ordered = sorted(front, key=lambda index: distances[index], reverse=True)
        selected.extend(ordered[: target_size - len(selected)])
        break
    return [population[index].clone() for index in selected[:target_size]]
