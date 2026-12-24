from __future__ import annotations

import math


Vector = tuple[float, float, float]


def nondominated_points(points: list[Vector]) -> list[Vector]:
    result: list[Vector] = []
    for point in points:
        dominated = False
        for other in points:
            if other == point:
                continue
            if all(a <= b for a, b in zip(other, point)) and any(a < b for a, b in zip(other, point)):
                dominated = True
                break
        if not dominated and point not in result:
            result.append(point)
    return result


def hypervolume_3d(points: list[Vector], reference: Vector) -> float:
    """Exact dominated hypervolume for a three-objective minimization front."""
    clipped = [
        point for point in nondominated_points(points)
        if all(point[i] < reference[i] for i in range(3))
    ]
    if not clipped:
        return 0.0
    x_values = sorted({point[0] for point in clipped} | {reference[0]})
    volume = 0.0
    for x0, x1 in zip(x_values, x_values[1:]):
        active = [point for point in clipped if point[0] <= x0]
        if not active:
            continue
        y_values = sorted({point[1] for point in active} | {reference[1]})
        area = 0.0
        for y0, y1 in zip(y_values, y_values[1:]):
            z_starts = [point[2] for point in active if point[1] <= y0]
            if z_starts:
                area += (y1 - y0) * max(0.0, reference[2] - min(z_starts))
        volume += (x1 - x0) * area
    return volume


def igd_plus(approximation: list[Vector], reference_front: list[Vector]) -> float:
    if not approximation or not reference_front:
        return math.inf
    distances = []
    for reference in reference_front:
        distances.append(
            min(
                math.sqrt(sum(max(candidate[i] - reference[i], 0.0) ** 2 for i in range(3)))
                for candidate in approximation
            )
        )
    return sum(distances) / len(distances)


def spacing(points: list[Vector]) -> float:
    if len(points) < 2:
        return 0.0
    nearest = []
    for i, point in enumerate(points):
        nearest.append(
            min(
                sum(abs(point[k] - other[k]) for k in range(3))
                for j, other in enumerate(points)
                if i != j
            )
        )
    mean = sum(nearest) / len(nearest)
    return math.sqrt(sum((value - mean) ** 2 for value in nearest) / (len(nearest) - 1))


def normalize_fronts(fronts: list[list[Vector]]) -> list[list[Vector]]:
    all_points = [point for front in fronts for point in front]
    if not all_points:
        return [[] for _ in fronts]
    minimum = [min(point[i] for point in all_points) for i in range(3)]
    maximum = [max(point[i] for point in all_points) for i in range(3)]
    spans = [maximum[i] - minimum[i] or 1.0 for i in range(3)]
    return [
        [tuple((point[i] - minimum[i]) / spans[i] for i in range(3)) for point in front]
        for front in fronts
    ]
