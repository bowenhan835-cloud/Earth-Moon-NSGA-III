from __future__ import annotations

import math
import random
from itertools import combinations

from .model import Individual


def objective_vector(individual: Individual) -> tuple[float, float, float]:
    if individual.objectives is not None:
        return individual.objectives
    penalty = 1.0e12 + individual.constraint_violation
    return (penalty, penalty, penalty)


def dominates(a: Individual, b: Individual) -> bool:
    if a.feasible and not b.feasible:
        return True
    if b.feasible and not a.feasible:
        return False
    if not a.feasible and not b.feasible:
        return a.constraint_violation < b.constraint_violation
    av, bv = objective_vector(a), objective_vector(b)
    return all(x <= y for x, y in zip(av, bv)) and any(x < y for x, y in zip(av, bv))


def non_dominated_sort(population: list[Individual]) -> tuple[list[list[int]], list[int]]:
    domination_sets: list[list[int]] = [[] for _ in population]
    dominated_count = [0] * len(population)
    fronts: list[list[int]] = [[]]
    rank = [0] * len(population)
    for i in range(len(population)):
        for j in range(i + 1, len(population)):
            if dominates(population[i], population[j]):
                domination_sets[i].append(j)
                dominated_count[j] += 1
            elif dominates(population[j], population[i]):
                domination_sets[j].append(i)
                dominated_count[i] += 1
        if dominated_count[i] == 0:
            fronts[0].append(i)
    front_index = 0
    while front_index < len(fronts) and fronts[front_index]:
        next_front: list[int] = []
        for i in fronts[front_index]:
            rank[i] = front_index
            for j in domination_sets[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        front_index += 1
    return fronts, rank


def simplex_reference_directions(divisions: int, objectives: int = 3) -> list[tuple[float, ...]]:
    if divisions < 1 or objectives < 2:
        raise ValueError("divisions must be >= 1 and objectives must be >= 2")

    directions: list[tuple[float, ...]] = []

    def build(prefix: list[int], remaining: int, slots: int) -> None:
        if slots == 1:
            values = prefix + [remaining]
            directions.append(tuple(value / divisions for value in values))
            return
        for value in range(remaining + 1):
            build(prefix + [value], remaining - value, slots - 1)

    build([], divisions, objectives)
    return directions


def _solve_linear(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    n = len(vector)
    augmented = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            return None
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [value / scale for value in augmented[col]]
        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            augmented[row] = [
                augmented[row][k] - factor * augmented[col][k]
                for k in range(n + 1)
            ]
    return [augmented[i][-1] for i in range(n)]


def normalize_objectives(vectors: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    if not vectors:
        return []
    dimensions = 3
    ideal = [min(vector[i] for vector in vectors) for i in range(dimensions)]
    translated = [[vector[i] - ideal[i] for i in range(dimensions)] for vector in vectors]
    extreme_indices: list[int] = []
    for objective in range(dimensions):
        weights = [1.0e-6] * dimensions
        weights[objective] = 1.0
        index = min(
            range(len(translated)),
            key=lambda row: max(translated[row][i] / weights[i] for i in range(dimensions)),
        )
        extreme_indices.append(index)
    matrix = [translated[index][:] for index in extreme_indices]
    plane = _solve_linear(matrix, [1.0] * dimensions)
    intercepts: list[float]
    if plane is None or any(value <= 1e-12 or not math.isfinite(value) for value in plane):
        intercepts = [max(row[i] for row in translated) for i in range(dimensions)]
    else:
        intercepts = [1.0 / value for value in plane]
        if any(value <= 1e-12 or not math.isfinite(value) for value in intercepts):
            intercepts = [max(row[i] for row in translated) for i in range(dimensions)]
    intercepts = [value if value > 1e-12 else 1.0 for value in intercepts]
    return [tuple(row[i] / intercepts[i] for i in range(dimensions)) for row in translated]


def associate(
    normalized: list[tuple[float, float, float]],
    directions: list[tuple[float, ...]],
) -> tuple[list[int], list[float]]:
    direction_norms = [math.sqrt(sum(value * value for value in direction)) for direction in directions]
    associations: list[int] = []
    distances: list[float] = []
    for point in normalized:
        point_norm_sq = sum(value * value for value in point)
        best_direction = 0
        best_distance = math.inf
        for index, direction in enumerate(directions):
            norm = direction_norms[index]
            projection = sum(a * b for a, b in zip(point, direction)) / norm
            perpendicular_sq = max(0.0, point_norm_sq - projection * projection)
            distance = math.sqrt(perpendicular_sq)
            if distance < best_distance:
                best_distance = distance
                best_direction = index
        associations.append(best_direction)
        distances.append(best_distance)
    return associations, distances


def environmental_select(
    population: list[Individual],
    target_size: int,
    directions: list[tuple[float, ...]],
    rng: random.Random,
) -> list[Individual]:
    if len(population) <= target_size:
        return [individual.clone() for individual in population]
    fronts, _ = non_dominated_sort(population)
    selected_indices: list[int] = []
    split_front: list[int] = []
    for front in fronts:
        if len(selected_indices) + len(front) <= target_size:
            selected_indices.extend(front)
        else:
            split_front = front
            break
    remaining = target_size - len(selected_indices)
    if remaining <= 0:
        return [population[i].clone() for i in selected_indices[:target_size]]
    if not split_front:
        rest = [i for i in range(len(population)) if i not in set(selected_indices)]
        selected_indices.extend(rest[:remaining])
        return [population[i].clone() for i in selected_indices]

    vectors = [objective_vector(individual) for individual in population]
    normalized = normalize_objectives(vectors)
    associations, distances = associate(normalized, directions)
    niche_count = [0] * len(directions)
    for index in selected_indices:
        niche_count[associations[index]] += 1

    candidate_by_niche: dict[int, list[int]] = {}
    for index in split_front:
        candidate_by_niche.setdefault(associations[index], []).append(index)

    while remaining > 0 and candidate_by_niche:
        eligible = list(candidate_by_niche)
        minimum = min(niche_count[niche] for niche in eligible)
        least_used = [niche for niche in eligible if niche_count[niche] == minimum]
        niche = rng.choice(least_used)
        candidates = candidate_by_niche[niche]
        if niche_count[niche] == 0:
            chosen = min(candidates, key=lambda index: distances[index])
        else:
            chosen = rng.choice(candidates)
        selected_indices.append(chosen)
        candidates.remove(chosen)
        niche_count[niche] += 1
        remaining -= 1
        if not candidates:
            del candidate_by_niche[niche]

    if remaining:
        used = set(selected_indices)
        rest = [i for front in fronts for i in front if i not in used]
        selected_indices.extend(rest[:remaining])
    return [population[i].clone() for i in selected_indices[:target_size]]


def first_front(population: list[Individual]) -> list[Individual]:
    fronts, _ = non_dominated_sort(population)
    return [population[index].clone() for index in fronts[0]] if fronts else []
