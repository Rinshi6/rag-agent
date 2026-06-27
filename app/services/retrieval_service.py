from pathlib import Path
from typing import List

from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService


class RetrievalService:
    def __init__(self, knowledge_base_dir: str | None = None):
        self.knowledge_base_dir = Path(knowledge_base_dir or "knowledge_base")
        self.chunking_service = ChunkingService()
        self.embedding_service = EmbeddingService()
        self.documents: List[dict] = []

    def _load_documents(self) -> List[dict]:
        if self.documents:
            return self.documents

        if not self.knowledge_base_dir.exists():
            return []

        documents: List[dict] = []
        for file_path in self.knowledge_base_dir.iterdir():
            if not file_path.is_file():
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            chunks = self.chunking_service.chunk_text(text)
            for chunk in chunks:
                documents.append({"source": str(file_path), "content": chunk})
        self.documents = documents
        return documents

    def _cosine_similarity(self, left: List[float], right: List[float]) -> float:
        if not left or not right:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = sum(a * a for a in left) ** 0.5
        norm_right = sum(b * b for b in right) ** 0.5
        if norm_left == 0 or norm_right == 0:
            return 0.0
        return dot / (norm_left * norm_right)

    def search(self, query: str, top_k: int = 3):
        documents = self._load_documents()
        if not documents:
            return []

        query_embedding = self.embedding_service.embed([query])[0]
        scored: List[tuple[float, dict]] = []
        for document in documents:
            chunk_embedding = self.embedding_service.embed([document["content"]])[0]
            score = self._cosine_similarity(query_embedding, chunk_embedding)
            scored.append((score, document))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [document for _, document in scored[:top_k]]
