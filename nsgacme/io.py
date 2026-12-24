from __future__ import annotations

import csv
import json
from pathlib import Path

from .model import Node, Scenario, canonical_edge


def _read_numeric_matrix(path: Path) -> list[list[float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [[float(cell.strip()) for cell in row] for row in csv.reader(handle) if row]
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{path} must contain a non-empty square matrix")
    return rows


def _read_default_links(path: Path, id_to_index: dict[str, int]) -> frozenset[tuple[int, int]]:
    if not path.exists():
        return frozenset()
    links: set[tuple[int, int]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row_no, row in enumerate(reader, start=1):
            if not row or row[0].strip().startswith("#"):
                continue
            if row_no == 1 and row[0].strip().lower() in {"source", "from", "node_a"}:
                continue
            if len(row) < 2:
                raise ValueError(f"invalid default link at {path}:{row_no}")
            try:
                a = id_to_index[row[0].strip()]
                b = id_to_index[row[1].strip()]
            except KeyError as exc:
                raise ValueError(f"unknown node id in {path}:{row_no}: {exc.args[0]}") from exc
            links.add(canonical_edge(a, b))
    return frozenset(links)


def load_scenario(directory: str | Path) -> Scenario:
    directory = Path(directory)
    metadata_path = directory / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing scenario metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw_nodes = metadata.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("metadata.json must contain a non-empty nodes list")
    nodes = tuple(
        Node(index=i, node_id=str(item["id"]), group=str(item["group"]))
        for i, item in enumerate(raw_nodes)
    )
    ids = [node.node_id for node in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("node ids must be unique")
    id_to_index = {node_id: i for i, node_id in enumerate(ids)}

    distance = _read_numeric_matrix(directory / str(metadata.get("distance_file", "distance.csv")))
    unit = str(metadata.get("distance_unit", "m")).lower()
    scale = {"m": 1.0, "meter": 1.0, "meters": 1.0, "km": 1000.0}.get(unit)
    if scale is None:
        raise ValueError(f"unsupported distance_unit: {unit}")
    distance_m = tuple(tuple(value * scale for value in row) for row in distance)

    visibility = _read_numeric_matrix(directory / str(metadata.get("visibility_file", "visibility.csv")))
    visible = tuple(tuple(bool(value) for value in row) for row in visibility)
    defaults = _read_default_links(
        directory / str(metadata.get("default_links_file", "default_links.csv")),
        id_to_index,
    )

    pair_override = None
    if "pairs" in metadata:
        pair_override = tuple((id_to_index[a], id_to_index[b]) for a, b in metadata["pairs"])

    return Scenario(
        state_id=str(metadata.get("state_id", directory.name)),
        nodes=nodes,
        distance_m=distance_m,
        visible=visible,
        default_links=defaults,
        max_degree=int(metadata.get("max_degree", 4)),
        pair_override=pair_override,
        metadata=metadata,
    )
