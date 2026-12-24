from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable

Edge = tuple[int, int]
Pair = tuple[int, int]
Path = tuple[int, ...]


def canonical_edge(a: int, b: int) -> Edge:
    if a == b:
        raise ValueError("self-links are not physical inter-satellite links")
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class Node:
    index: int
    node_id: str
    group: str


@dataclass(frozen=True)
class Scenario:
    state_id: str
    nodes: tuple[Node, ...]
    distance_m: tuple[tuple[float, ...], ...]
    visible: tuple[tuple[bool, ...], ...]
    default_links: frozenset[Edge]
    max_degree: int = 4
    failed_nodes: frozenset[int] = frozenset()
    pair_override: tuple[Pair, ...] | None = None
    metadata: dict[str, object] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        n = len(self.nodes)
        if n == 0:
            raise ValueError("scenario must contain at least one node")
        if tuple(node.index for node in self.nodes) != tuple(range(n)):
            raise ValueError("node indices must be contiguous and start at zero")
        if len(self.distance_m) != n or any(len(row) != n for row in self.distance_m):
            raise ValueError(f"distance matrix must be {n}x{n}")
        if len(self.visible) != n or any(len(row) != n for row in self.visible):
            raise ValueError(f"visibility matrix must be {n}x{n}")
        if self.max_degree < 1:
            raise ValueError("max_degree must be positive")
        for i in range(n):
            if self.distance_m[i][i] != 0:
                raise ValueError("distance matrix diagonal must be zero")
            for j in range(i + 1, n):
                if abs(self.distance_m[i][j] - self.distance_m[j][i]) > 1e-6:
                    raise ValueError(f"distance matrix is not symmetric at ({i}, {j})")
                if self.visible[i][j] != self.visible[j][i]:
                    raise ValueError(f"visibility matrix is not symmetric at ({i}, {j})")
        for edge in self.default_links:
            a, b = edge
            if edge != canonical_edge(a, b) or not (0 <= a < n and 0 <= b < n):
                raise ValueError(f"invalid default link: {edge}")
            if not self.visible[a][b]:
                raise ValueError(f"default link {edge} is not geometrically visible")
        bad_failed = [i for i in self.failed_nodes if not 0 <= i < n]
        if bad_failed:
            raise ValueError(f"failed node indices are out of range: {bad_failed}")
        degree = self.degree_map(self.default_links)
        over = [i for i, value in enumerate(degree) if value > self.max_degree]
        if over:
            raise ValueError(f"default links already violate max_degree at nodes {over}")

    @property
    def earth_nodes(self) -> tuple[int, ...]:
        return tuple(n.index for n in self.nodes if n.group.lower() == "earth")

    @property
    def lunar_nodes(self) -> tuple[int, ...]:
        return tuple(n.index for n in self.nodes if n.group.lower() == "lunar")

    @property
    def pairs(self) -> tuple[Pair, ...]:
        if self.pair_override is not None:
            pairs = self.pair_override
        else:
            pairs = tuple((a, b) for a in self.earth_nodes for b in self.lunar_nodes)
        return tuple(pair for pair in pairs if not (set(pair) & self.failed_nodes))

    @property
    def active_nodes(self) -> tuple[int, ...]:
        return tuple(i for i in range(len(self.nodes)) if i not in self.failed_nodes)

    @property
    def candidate_links(self) -> frozenset[Edge]:
        links: set[Edge] = set()
        n = len(self.nodes)
        for i in range(n):
            if i in self.failed_nodes:
                continue
            for j in range(i + 1, n):
                if j in self.failed_nodes:
                    continue
                if self.visible[i][j] and self.distance_m[i][j] > 0:
                    links.add((i, j))
        return frozenset(links)

    def degree_map(self, links: Iterable[Edge]) -> tuple[int, ...]:
        degree = [0] * len(self.nodes)
        for a, b in set(links):
            degree[a] += 1
            degree[b] += 1
        return tuple(degree)

    def with_failed_nodes(
        self,
        failed_nodes: Iterable[int],
        *,
        pair_override: Iterable[Pair] | None = None,
    ) -> "Scenario":
        failed = frozenset(failed_nodes)
        defaults = frozenset(e for e in self.default_links if not (set(e) & failed))
        pairs = tuple(pair_override) if pair_override is not None else self.pair_override
        return replace(
            self,
            failed_nodes=failed,
            default_links=defaults,
            pair_override=pairs,
        )


@dataclass
class Individual:
    additional_links: frozenset[Edge]
    routes: dict[Pair, Path] = field(default_factory=dict)
    objectives: tuple[float, float, float] | None = None
    constraint_violation: float = float("inf")

    @property
    def feasible(self) -> bool:
        return self.constraint_violation == 0 and self.objectives is not None

    @property
    def signature(self) -> tuple[Edge, ...]:
        return tuple(sorted(self.additional_links))

    def clone(self) -> "Individual":
        return Individual(
            additional_links=frozenset(self.additional_links),
            routes=dict(self.routes),
            objectives=self.objectives,
            constraint_violation=self.constraint_violation,
        )
