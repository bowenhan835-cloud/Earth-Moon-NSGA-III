from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DescriptiveStatistics:
    n: int
    mean: float
    standard_deviation: float
    ci95_low: float
    ci95_high: float


@dataclass(frozen=True)
class WilcoxonResult:
    n: int
    statistic: float
    p_value: float
    rank_biserial: float


def describe(values: list[float]) -> DescriptiveStatistics:
    if not values:
        raise ValueError("values must not be empty")
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return DescriptiveStatistics(n, mean, 0.0, mean, mean)
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    standard_deviation = math.sqrt(variance)
    # Conservative Student-t critical values for common small sample sizes.
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        24: 2.064, 29: 2.045,
    }
    degrees = n - 1
    if degrees in t_table:
        critical = t_table[degrees]
    elif degrees < 24:
        critical = 2.086
    elif degrees < 29:
        critical = 2.064
    elif degrees < 60:
        critical = 2.000
    else:
        critical = 1.960
    half_width = critical * standard_deviation / math.sqrt(n)
    return DescriptiveStatistics(n, mean, standard_deviation, mean - half_width, mean + half_width)


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = ((position + 1) + end) / 2.0
        for index in order[position:end]:
            ranks[index] = average
        position = end
    return ranks


def wilcoxon_signed_rank(left: list[float], right: list[float]) -> WilcoxonResult:
    if len(left) != len(right):
        raise ValueError("paired samples must have equal length")
    differences = [a - b for a, b in zip(left, right) if a != b]
    n = len(differences)
    if n == 0:
        return WilcoxonResult(0, 0.0, 1.0, 0.0)
    ranks = _average_ranks([abs(value) for value in differences])
    positive = sum(rank for rank, difference in zip(ranks, differences) if difference > 0)
    negative = sum(rank for rank, difference in zip(ranks, differences) if difference < 0)
    statistic = min(positive, negative)
    total = positive + negative
    effect = (positive - negative) / total if total else 0.0

    if n <= 20:
        doubled_ranks = [round(rank * 2) for rank in ranks]
        distribution = {0: 1}
        for rank in doubled_ranks:
            updated = dict(distribution)
            for value, count in distribution.items():
                updated[value + rank] = updated.get(value + rank, 0) + count
            distribution = updated
        observed = round(statistic * 2)
        full = sum(doubled_ranks)
        extreme = sum(count for value, count in distribution.items() if value <= observed or value >= full - observed)
        p_value = min(1.0, extreme / (2 ** n))
    else:
        mean = n * (n + 1) / 4.0
        tie_counts: dict[float, int] = {}
        for value in map(abs, differences):
            tie_counts[value] = tie_counts.get(value, 0) + 1
        tie_adjustment = sum(count * (count + 1) * (2 * count + 1) for count in tie_counts.values())
        variance = (n * (n + 1) * (2 * n + 1) - tie_adjustment) / 24.0
        z = (abs(statistic - mean) - 0.5) / math.sqrt(max(variance, 1e-12))
        p_value = math.erfc(z / math.sqrt(2.0))
    return WilcoxonResult(n, statistic, p_value, effect)


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [0.0] * count
    running = 0.0
    for position, index in enumerate(order):
        value = min(1.0, (count - position) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted
