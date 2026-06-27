from pathlib import Path
from typing import List

from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.vector_store_service import VectorStoreService


class KnowledgeService:
    def __init__(self, knowledge_base_dir: str | None = None):
        self.knowledge_base_dir = Path(knowledge_base_dir or "knowledge_base")
        self.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        self.chunking_service = ChunkingService()
        self.embedding_service = EmbeddingService()
        self.vector_store_service = VectorStoreService()

    def list_files(self) -> List[str]:
        if not self.knowledge_base_dir.exists():
            return []
        return [str(path) for path in self.knowledge_base_dir.iterdir() if path.is_file()]

    def ingest(self) -> List[str]:
        files = self.list_files()
        for file_path in files:
            text = self.read_text(file_path)
            chunks = self.chunking_service.chunk_text(text)
            embeddings = self.embedding_service.embed(chunks)
            self.vector_store_service.upsert(
                [
                    {"content": chunk, "source": file_path, "embedding": embedding}
                    for chunk, embedding in zip(chunks, embeddings)
                ]
            )
        return files

    def read_text(self, file_path: str) -> str:
        path = Path(file_path)
        if path.exists() and path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore")
        return ""
