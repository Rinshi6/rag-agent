from sqlalchemy import Column, Integer, String, Text

from app.config.settings import settings
from app.db.base import Base

try:
    from pgvector.sqlalchemy import Vector
except ImportError:  # pragma: no cover - fallback for environments without pgvector installed
    EmbeddingType = Text
else:
    EmbeddingType = Vector(settings.embedding_dimension)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    source = Column(String, nullable=True)
    embedding = Column(EmbeddingType, nullable=True)
