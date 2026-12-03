from __future__ import annotations

import hashlib
import numpy as np

from .embeddings import EmbeddingModel
from .kg_extractor import KGExtractor


def build_graph(
    row,
    embedder=None,
    synonym_threshold=0.7,
    *,
    extractor=None
):
    if extractor is None:
        raise RuntimeError(
            "LLM KGExtractor is required for graph construction"
        )

    emb = embedder or EmbeddingModel()

    chunks = []
    nodes = []
    edges = []

    seen_entities = {}
    entity_vectors = {}
    edge_index = {}

    zero_vector = np.zeros(
        emb.dimension,
        dtype=np.float32
    ).tolist()

    def encode_document(text):
        return emb.encode(
            "search_document: " + text
        )

    def add_edge(source, target, relation, edge_type, cid):

        key = f"{source}|{relation}|{target}|{edge_type}"

        eid = "edge-" + hashlib.sha256(
            key.encode()
        ).hexdigest()[:24]

        if eid in edge_index:
            edge = edge_index[eid]

            if cid not in edge["chunk_ids"]:
                edge["chunk_ids"].append(cid)

            return eid

        edge = {
            "id": eid,
            "source": source,
            "target": target,
            "type": edge_type,
            "label": relation,
            "chunk_ids": [cid],
            "embedding": zero_vector.copy()
        }

        edges.append(edge)
        edge_index[eid] = edge

        return eid

    def add_entity(label):

        key = label.strip().casefold()

        if key in seen_entities:
            return seen_entities[key]

        vector = encode_document(label)

        if entity_vectors:

            best_id, best_score = max(
                (
                    (eid, float(np.dot(vector, v)))
                    for eid, v in entity_vectors.items()
                ),
                key=lambda item: item[1]
            )

            if best_score >= synonym_threshold:
                candidate = next(
                    n["label"] for n in nodes
                    if n["id"] == best_id
                )

                def acronym(value):
                    return "".join(
                        word[0] for word in value.split()
                        if word
                    ).casefold()

                def equivalent(a, b):
                    a, b = a.strip(), b.strip()

                    if a.casefold() == b.casefold():
                        return True

                    if a.isupper() and len(a) >= 2 and " " in b:
                        return a.casefold() == acronym(b)

                    if b.isupper() and len(b) >= 2 and " " in a:
                        return b.casefold() == acronym(a)

                    return False

                if equivalent(label, candidate):
                    seen_entities[key] = best_id
                    return best_id

        eid = "entity-" + hashlib.sha256(
            key.encode()
        ).hexdigest()[:24]

        seen_entities[key] = eid
        entity_vectors[eid] = vector

        nodes.append({
            "id": eid,
            "type": "entity",
            "label": label,
            "embedding": vector.tolist()
        })

        return eid

    for document_index, (title, sentences) in enumerate(
        row["context"]
    ):

        if not sentences:
            continue

        text = title + "\n" + " ".join(sentences)

        cid = str(len(chunks))
        anchor = f"anchor-{cid}"

        document_vector = encode_document(text)

        chunks.append({
            "id": cid,
            "title": title,
            "sentence_index": 0,
            "sentence_indices": list(range(len(sentences))),
            "document_index": document_index,
            "text": text,
            "embedding": document_vector.tolist()
        })

        nodes.append({
            "id": cid,
            "type": "chunk",
            "label": text,
            "embedding": document_vector.tolist()
        })

        nodes.append({
            "id": anchor,
            "type": "anchor",
            "label": title,
            "embedding": encode_document(title).tolist()
        })

        add_edge(
            anchor,
            cid,
            "contains",
            "connection",
            cid
        )

        extracted = extractor.extract(text)

        local_entities = {}

        for label in extracted["entities"]:

            eid = add_entity(label)

            local_entities[label.casefold()] = eid

            add_edge(
                eid,
                anchor,
                "mentioned in",
                "relation",
                cid
            )

        for triple in extracted["triples"]:

            subject = local_entities[
                triple["subject"].casefold()
            ]

            obj = local_entities[
                triple["object"].casefold()
            ]

            if subject == obj:
                continue

            add_edge(
                subject,
                obj,
                triple["relation"],
                "relation",
                cid
            )

    graph = {
        "schema_version": 3,
        "example_id": row["_id"],
        "chunks": chunks,
        "nodes": nodes,
        "edges": edges,
        "dimension": emb.dimension,
        "embedding_backend": emb.backend,
        "extraction_backend": "llm",
        "memory": {},
        "construction_statistics": extractor.statistics()
    }

    return graph
