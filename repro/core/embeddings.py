from __future__ import annotations

import os
import hashlib
import re
import numpy as np


class EmbeddingModel:
    """Real Nomic embeddings with explicit offline test mode."""

    def __init__(
        self,
        name="nomic-ai/nomic-embed-text-v2-moe",
        device="cpu",
        dimension=768
    ):
        self.name = name
        self.device = device
        self.dimension = int(dimension)
        self._model = None

        self.offline = (
            os.getenv(
                "REMINDRAG_USE_LOCAL_EMBEDDING", "1"
            ) == "0"
        )

        if self.offline:
            self.backend = "offline_hash"
            print("WARNING: Offline test embeddings enabled")
            return

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                name,
                device=device,
                trust_remote_code=True
            )

            self.dimension = int(
                self._model.get_sentence_embedding_dimension()
            )

            self.backend = "nomic"

            print(
                f"Loaded {name} | "
                f"device={device} | "
                f"dimension={self.dimension}"
            )

        except Exception as error:
            raise RuntimeError(
                f"Failed to load real embedding model: {error}"
            ) from error

    def encode(self, texts):
        one = isinstance(texts, str)
        values = [texts] if one else list(texts)

        if not values:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        if self._model is not None:
            arr = np.asarray(
                self._model.encode(
                    values,
                    normalize_embeddings=True
                ),
                dtype=np.float32
            )

        elif self.offline:
            arr = np.stack([
                self._hash_vector(x) for x in values
            ]).astype(np.float32)

        else:
            raise RuntimeError(
                "Real embedding model is unavailable"
            )

        if not np.isfinite(arr).all():
            raise RuntimeError("Invalid embedding values")

        return arr[0] if one else arr

    def _hash_vector(self, text):
        vec = np.zeros(
            self.dimension,
            dtype=np.float32
        )

        tokens = re.findall(
            r"[\w]+", str(text).lower()
        )

        for token in tokens:
            digest = hashlib.blake2b(
                token.encode(),
                digest_size=16
            ).digest()

            for off in (0, 4, 8, 12):
                idx = int.from_bytes(
                    digest[off:off+4],
                    "little"
                ) % self.dimension

                vec[idx] += (
                    1.0 if digest[off] & 1 else -1.0
                )

        norm = np.linalg.norm(vec)

        return vec / norm if norm else vec

    def query(self, text):
        return np.asarray(
            self.encode(
                text if text.startswith("search_query:")
                else "search_query: " + text
            ),
            dtype=np.float32
        )
