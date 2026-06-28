from typing import List, Dict, Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from app.config.settings import settings
from app.db.base import SessionLocal
from app.db.models import DocumentChunk


class VectorStoreService:
    def __init__(self, connection_string: str | None = None):
        self.connection_string = connection_string

    def check_connection(self) -> bool:
        import logging

        logger = logging.getLogger(__name__)
        try:
            with SessionLocal() as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            logger.exception("VectorStoreService.check_connection failed")
            return False


    def ensure_database_exists(self) -> None:
        maintenance_url = URL.create(
            "postgresql",
            username=settings.postgres_user,
            password=settings.postgres_password,
            host=settings.postgres_host,
            port=settings.postgres_port,
            database="postgres",
        )
        maintenance_engine = create_engine(maintenance_url, isolation_level="AUTOCOMMIT")

        with maintenance_engine.begin() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :database_name"),
                {"database_name": settings.postgres_db},
            ).scalar()
            if not exists:
                database_name = conn.dialect.identifier_preparer.quote(settings.postgres_db)
                conn.execute(text(f"CREATE DATABASE {database_name}"))

    def create_tables(self) -> None:
        from app.db.base import Base, engine

        self.ensure_database_exists()
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=engine)

    def upsert(self, chunks: List[Dict[str, Any]]) -> None:
        with SessionLocal() as session:
            for chunk in chunks:
                session.add(DocumentChunk(content=chunk.get("content"), source=chunk.get("source"), embedding=chunk.get("embedding")))
            session.commit()

    def _format_vector(self, embedding: List[float]) -> str:
        if len(embedding) != settings.embedding_dimension:
            raise ValueError(f"Embedding dimension must be {settings.embedding_dimension}, got {len(embedding)}")
        return f"[{','.join(str(float(value)) for value in embedding)}]"

    def similarity_search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
        formatted_embedding = self._format_vector(query_embedding)
        with SessionLocal() as session:
            rows = session.execute(
                text(
                    """
                    SELECT content, source
                    FROM document_chunks
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <-> CAST(:embedding AS vector)
                    LIMIT :top_k
                    """
                ),
                {"embedding": formatted_embedding, "top_k": top_k},
            ).fetchall()
            return [{"content": row[0], "source": row[1]} for row in rows]
