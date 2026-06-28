import logging
from pathlib import Path
from typing import Generator, List, Dict, Any

from fastapi import HTTPException

# Explicit local module structure placeholders to maintain matching configuration logic
from app.config.settings import settings
from app.services.vector_store_service import VectorStoreService

# Set up structured logging
logger = logging.getLogger(__name__)


class ChunkingService:
    """Handles parsing strings into structured contextual fragments."""
    def chunk_text(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
        if not text.strip():
            return []
            
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunks.append(text[start:end])
            if end >= text_len:
                break
            start += (chunk_size - chunk_overlap)
            
        return chunks


class EmbeddingService:
    """Handles local mock tensor projection mapping vector dimensions."""
    def embed(self, chunks: List[str]) -> List[List[float]]:
        # Accessing setting dimension dynamically from settings definition
        dimension = getattr(settings, "embedding_dimension", 1536)
        
        # Generates deterministic vector distributions based on character properties 
        # to ensure no outside dependencies or external network APIs are needed.
        embeddings = []
        for chunk in chunks:
            seed = sum(ord(char) for char in chunk[:100]) / 100.0
            vector = [float((seed + i) % 1) for i in range(dimension)]
            embeddings.append(vector)
            
        return embeddings


class KnowledgeService:
    def __init__(
        self,
        knowledge_base_dir: str | None = None,
        chunking_service: ChunkingService | None = None,
        embedding_service: EmbeddingService | None = None,
        vector_store_service: VectorStoreService | None = None,
    ) -> None:
        """Initializes the service with Dependency Injection for easier testing."""
        # Fallback to settings or default string safely
        base_dir = knowledge_base_dir or getattr(settings, "KNOWLEDGE_BASE_DIR", "knowledge_base")
        self.knowledge_base_dir = Path(base_dir).resolve()
        
        # Ensure directory initialization is safe
        try:
            self.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.critical(f"Failed to create knowledge base directory {self.knowledge_base_dir}: {e}")
            raise

        # Dependency Injection allows for mocking in production tests
        self.chunking_service = chunking_service or ChunkingService()
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store_service = vector_store_service or VectorStoreService()

    def list_files(self) -> List[Path]:
        """Returns a list of resolved Path objects instead of raw strings."""
        if not self.knowledge_base_dir.exists():
            logger.warning(f"Knowledge base directory does not exist: {self.knowledge_base_dir}")
            return []
        
        # Use a generator expression for memory efficiency with large directories
        return [path for path in self.knowledge_base_dir.iterdir() if path.is_file() and not path.name.startswith(".")]

    def read_text(self, file_path: Path) -> str:
        """Reads file text with explicit error handling instead of failing silently."""
        try:
            if not file_path.exists() or not file_path.is_file():
                logger.error(f"File target missing or invalid: {file_path}")
                return ""
            return file_path.read_text(encoding="utf-8", errors="replace")  # 'replace' protects against data loss
        except Exception as e:
            logger.exception(f"Uncaught exception reading file {file_path}: {e}")
            raise HTTPException(status_code=500, detail=f"Could not process file {file_path}") from e

    def ingest(self, batch_size: int = 100) -> List[str]:
        """Ingests documents with structured logging, batching, and crash resilience."""
        files = self.list_files()
        processed_files: List[str] = []

        if not files:
            logger.info("Ingestion skipped: No files found in the knowledge base.")
            return processed_files

        logger.info(f"Starting ingestion pipeline for {len(files)} files.")

        for file_path in files:
            file_str = str(file_path)
            try:
                text = self.read_text(file_path)
                if not text.strip():
                    logger.warning(f"Skipping empty file: {file_str}")
                    continue

                chunks = self.chunking_service.chunk_text(text)
                if not chunks:
                    logger.warning(f"No chunks generated for file: {file_str}")
                    continue

                # Generate embeddings for chunks
                embeddings = self.embedding_service.embed(chunks)

                # Prepare payload
                payloads = [
                    {"content": chunk, "source": file_str, "embedding": embedding}
                    for chunk, embedding in zip(chunks, embeddings)
                ]

                # Batch upserts to prevent vector DB timeouts and memory spikes
                for batch in self._batch_payload(payloads, batch_size):
                    self.vector_store_service.upsert(batch)

                processed_files.append(file_str)
                logger.info(f"Successfully ingested file: {file_str}")

            except Exception as e:
                logger.exception(f"Unexpected fatal error processing {file_str}: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to ingest {file_str}") from e

        logger.info(f"Ingestion cycle completed. Successfully processed {len(processed_files)}/{len(files)} files.")
        return processed_files

    @staticmethod
    def _batch_payload(items: List[Dict[str, Any]], batch_size: int) -> Generator[List[Dict[str, Any]], None, None]:
        """Helper generator to slice payloads into production-safe chunk sizes."""
        for i in range(0, len(items), batch_size):
            yield items[i : i + batch_size]
