from pathlib import Path
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_postgres import PGVector
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.config.settings import settings


class RetrievalService:
    def __init__(self, knowledge_base_dir: str | None = None):
        self.knowledge_base_dir = Path(knowledge_base_dir or "knowledge_base")
        self.chunking_service = ChunkingService()
        self.embedding_service = EmbeddingService()
        
        # Connection string structure: postgresql+psycopg://user:password@host:port/dbname
        self.connection_string = settings.database_url
        self.collection_name = "knowledge_base_embeddings"
        
        # Initialize LangChain's pgvector wrapper
        self.vector_store = PGVector(
            embeddings=self.embedding_service.embeddings_model,
            collection_name=self.collection_name,
            connection=self.connection_string,
            use_jsonb=True, # Stores metadata fields in flexible JSONB columns
        )

    def ingest_knowledge_base(self):
        """Reads, chunks, and indexes files into PostgreSQL if they are not already ingested."""
        if not self.knowledge_base_dir.exists():
            return

        # 1. Read files manually or using a standard loader
        final_chunks: List[Document] = []
        for file_path in self.knowledge_base_dir.iterdir():
            if not file_path.is_file():
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            chunks = self.chunking_service.chunk_text(text)
            
            for chunk in chunks:
                final_chunks.append(
                    Document(
                        page_content=chunk, 
                        metadata={"source": str(file_path)}
                    )
                )

        if final_chunks:
            # 2. Add documents to postgres. It computes embeddings in optimized batches
            # and automatically avoids duplicating exact documents if configured.
            self.vector_store.add_documents(final_chunks)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Queries the PostgreSQL database using standard vector distance operators."""
        # Executes vector similarity search directly inside the database engine
        results_with_scores = self.vector_store.similarity_search_with_score(query, k=top_k)
        
        formatted_results = []
        for doc, score in results_with_scores:
            formatted_results.append({
                "source": doc.metadata.get("source"),
                "content": doc.page_content,
                "score": float(score)  # Returns distance score (lower is closer for L2)
            })
            
        return formatted_results
