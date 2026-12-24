from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .model import Edge, Individual, Pair, Path, Scenario, canonical_edge

SPEED_OF_LIGHT_M_S = 299_792_458.0


class UnionFind:
    def __init__(self, nodes: Iterable[int]) -> None:
        self.parent = {node: node for node in nodes}
        self.rank = {node: 0 for node in nodes}

    def find(self, node: int) -> int:
        parent = self.parent[node]
        if parent != node:
            self.parent[node] = self.find(parent)
        return self.parent[node]

    def union(self, a: int, b: int) -> bool:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return False
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1
        return True


def _adjacency(scenario: Scenario, links: Iterable[Edge]) -> dict[int, list[tuple[int, float]]]:
    adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for a, b in set(links):
        distance = scenario.distance_m[a][b]
        adjacency[a].append((b, distance))
        adjacency[b].append((a, distance))
    return adjacency


def shortest_path(scenario: Scenario, links: Iterable[Edge], pair: Pair) -> Path | None:
    source, target = pair
    if source in scenario.failed_nodes or target in scenario.failed_nodes:
        return None
    adjacency = _adjacency(scenario, links)
    queue: list[tuple[float, int]] = [(0.0, source)]
    distance = {source: 0.0}
    previous: dict[int, int] = {}
    while queue:
        current_distance, current = heapq.heappop(queue)
        if current == target:
            break
        if current_distance != distance.get(current):
            continue
        for neighbor, weight in adjacency.get(current, []):
            candidate = current_distance + weight
            if candidate < distance.get(neighbor, math.inf):
                distance[neighbor] = candidate
                previous[neighbor] = current
                heapq.heappush(queue, (candidate, neighbor))
    if target not in distance:
        return None
    path = [target]
    while path[-1] != source:
        path.append(previous[path[-1]])
    path.reverse()
    return tuple(path)


def derive_routes(scenario: Scenario, links: Iterable[Edge]) -> dict[Pair, Path]:
    link_set = frozenset(links)
    routes: dict[Pair, Path] = {}
    for pair in scenario.pairs:
        path = shortest_path(scenario, link_set, pair)
        if path is not None:
            routes[pair] = path
    return routes


def path_delay_s(scenario: Scenario, path: Path) -> float:
    return sum(scenario.distance_m[a][b] for a, b in zip(path, path[1:])) / SPEED_OF_LIGHT_M_S


def evaluate_individual(scenario: Scenario, individual: Individual) -> Individual:
    all_links = scenario.default_links | individual.additional_links
    candidate_links = scenario.candidate_links
    invalid_edges = sum(1 for edge in all_links if edge not in candidate_links)
    degree = scenario.degree_map(all_links)
    degree_excess = sum(max(0, value - scenario.max_degree) for value in degree)
    routes = derive_routes(scenario, all_links)
    missing = len(scenario.pairs) - len(routes)
    invalid_paths = 0
    for pair, path in routes.items():
        if not path or path[0] != pair[0] or path[-1] != pair[1] or len(path) != len(set(path)):
            invalid_paths += 1
        for a, b in zip(path, path[1:]):
            if canonical_edge(a, b) not in all_links:
                invalid_paths += 1
                break
    violation = float(invalid_edges + degree_excess + missing + invalid_paths)
    if violation:
        individual.routes = routes
        individual.objectives = None
        individual.constraint_violation = violation
        return individual
    delays = [path_delay_s(scenario, routes[pair]) for pair in scenario.pairs]
    path_sizes = [len(set(routes[pair])) for pair in scenario.pairs]
    individual.routes = routes
    individual.objectives = (
        max(delays),
        sum(delays) / len(delays),
        sum(path_sizes) / len(path_sizes),
    )
    individual.constraint_violation = 0.0
    return individual


def _pairs_connected(scenario: Scenario, links: Iterable[Edge]) -> bool:
    uf = UnionFind(scenario.active_nodes)
    for a, b in links:
        uf.union(a, b)
    return all(uf.find(a) == uf.find(b) for a, b in scenario.pairs)


@dataclass(frozen=True)
class RepairConfig:
    attempts: int = 80
    extra_edge_probability: float = 0.12


def repair_topology(
    scenario: Scenario,
    preferred_links: Iterable[Edge],
    rng: random.Random,
    config: RepairConfig = RepairConfig(),
) -> Individual:
    candidate = set(scenario.candidate_links)
    defaults = set(scenario.default_links)
    preferred = [edge for edge in set(preferred_links) if edge in candidate and edge not in defaults]
    best: Individual | None = None

    for _ in range(config.attempts):
        links = set(defaults)
        degree = list(scenario.degree_map(links))
        uf = UnionFind(scenario.active_nodes)
        for edge in links:
            uf.union(*edge)

        preferred_order = preferred[:]
        rng.shuffle(preferred_order)
        preferred_order.sort(key=lambda edge: scenario.distance_m[edge[0]][edge[1]] * rng.uniform(0.65, 1.35))

        # Reserve degree capacity for global connectivity.  The recovered code
        # used to add every short preferred edge first; on the 38-node satellite
        # topology that can saturate each orbital ring before any inter-ring
        # bridge is installed.  First accept only edges that merge components.
        for a, b in preferred_order:
            if _pairs_connected(scenario, links):
                break
            if degree[a] >= scenario.max_degree or degree[b] >= scenario.max_degree:
                continue
            if uf.find(a) == uf.find(b):
                continue
            links.add((a, b))
            degree[a] += 1
            degree[b] += 1
            uf.union(a, b)

        remaining = list(candidate - links)
        rng.shuffle(remaining)
        remaining.sort(key=lambda edge: scenario.distance_m[edge[0]][edge[1]] * rng.uniform(0.4, 1.6))

        progress = True
        while progress and not _pairs_connected(scenario, links):
            progress = False
            for a, b in remaining:
                if (a, b) in links:
                    continue
                if degree[a] >= scenario.max_degree or degree[b] >= scenario.max_degree:
                    continue
                if uf.find(a) == uf.find(b):
                    continue
                links.add((a, b))
                degree[a] += 1
                degree[b] += 1
                uf.union(a, b)
                progress = True
                if _pairs_connected(scenario, links):
                    break

        if not _pairs_connected(scenario, links):
            current = evaluate_individual(scenario, Individual(frozenset(links - defaults)))
            if best is None or current.constraint_violation < best.constraint_violation:
                best = current
            continue

        # After connectivity has been secured, preserve as many parental or
        # otherwise preferred links as the physical degree limit permits.
        for a, b in preferred_order:
            if (a, b) in links:
                continue
            if degree[a] >= scenario.max_degree or degree[b] >= scenario.max_degree:
                continue
            links.add((a, b))
            degree[a] += 1
            degree[b] += 1

        for a, b in remaining:
            if rng.random() >= config.extra_edge_probability:
                continue
            if (a, b) in links or degree[a] >= scenario.max_degree or degree[b] >= scenario.max_degree:
                continue
            links.add((a, b))
            degree[a] += 1
            degree[b] += 1

        current = evaluate_individual(scenario, Individual(frozenset(links - defaults)))
        if current.feasible:
            return current
        if best is None or current.constraint_violation < best.constraint_violation:
            best = current

    if best is None:
        best = evaluate_individual(scenario, Individual(frozenset()))
    return best


def random_individual(
    scenario: Scenario,
    rng: random.Random,
    config: RepairConfig = RepairConfig(),
) -> Individual:
    preferred = [edge for edge in scenario.candidate_links if rng.random() < 0.18]
    return repair_topology(scenario, preferred, rng, config)


def validate_scenario_feasibility(scenario: Scenario, seed: int = 0) -> Individual:
    individual = repair_topology(
        scenario,
        scenario.candidate_links - scenario.default_links,
        random.Random(seed),
        RepairConfig(attempts=200, extra_edge_probability=0.0),
    )
    if not individual.feasible:
        raise ValueError(
            "no degree-constrained topology connecting all required pairs was found; "
            f"best violation={individual.constraint_violation}"
        )
    return individual
