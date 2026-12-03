from __future__ import annotations

import numpy as np
from repro.state import positive_update, negative_update


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def update_edges(
    graph,
    edge_ids,
    query_vector,
    effective=True
):
    u = normalize(query_vector)
    wanted = set(edge_ids)
    updated = []

    for edge in graph.get("edges", []):

        if edge["id"] not in wanted:
            continue

        if edge["type"] == "connection":
            continue

        v = np.asarray(
            edge["embedding"],
            dtype=np.float32
        )

        if v.shape != u.shape:
            raise ValueError(
                "Memory vector dimension mismatch"
            )

        new_vector = (
            positive_update(v, u)
            if effective
            else negative_update(v, u)
        )

        if not np.isfinite(new_vector).all():
            raise RuntimeError("Invalid memory update")

        edge["embedding"] = new_vector.tolist()
        updated.append(edge["id"])

    return updated


def edge_score(
    edge,
    query_vector,
    target_node,
    alpha=0.1
):
    u = normalize(query_vector)

    v = np.asarray(
        edge["embedding"],
        dtype=np.float32
    )

    h = np.asarray(
        target_node.get("embedding", []),
        dtype=np.float32
    )

    if v.shape != u.shape:
        raise ValueError("Invalid edge dimensions")

    memory_similarity = float(np.dot(u, v))

    semantic_similarity = (
        float(np.dot(u, normalize(h)))
        if h.shape == u.shape
        else 0.0
    )

    return (
        alpha * semantic_similarity
        + (1 - alpha) * memory_similarity
    )


def replay_edges(
    graph,
    query_vector,
    threshold=0.55,
    max_edges=32,
    *,
    source_id,
    alpha=0.1,
    excluded=None
):
    nodes = {
        n["id"]: n
        for n in graph["nodes"]
    }

    excluded = set(excluded or [])
    scored = []

    for edge in graph["edges"]:

        if edge["id"] in excluded:
            continue

        if edge["type"] == "connection":
            continue

        if source_id not in (
            edge["source"], edge["target"]
        ):
            continue

        target = (
            edge["target"]
            if edge["source"] == source_id
            else edge["source"]
        )

        score = edge_score(
            edge,
            query_vector,
            nodes[target],
            alpha
        )

        if score >= threshold:
            scored.append((score, edge))

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        edge
        for _, edge in scored[:max_edges]
    ]
