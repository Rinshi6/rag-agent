import hashlib
from typing import List

from app.config.settings import settings


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", dimension: int | None = None):
        self.model_name = model_name
        self.dimension = dimension or settings.embedding_dimension

    def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for text in texts:
            vector: List[float] = []
            seed = text.encode("utf-8")
            counter = 0
            while len(vector) < self.dimension:
                digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
                vector.extend((byte - 128) / 128 for byte in digest)
                counter += 1
            embeddings.append(vector)
        return [embedding[: self.dimension] for embedding in embeddings]
