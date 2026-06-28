import logging
from typing import List, Dict, Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings  # Added to create dummy interface
from langchain_postgres import PGVector

from app.config.settings import settings
from app.db.base import SessionLocal, engine


logger = logging.getLogger(__name__)


class PreComputedEmbeddings(Embeddings):
    """Dummy embedding class to satisfy LangChain's internal validation.
    Used because vectors are generated upstream and passed directly.
    """
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # This will not be called because we pass pre-computed vectors to add_documents
        return []

    def embed_query(self, text: str) -> List[float]:
        # This will not be called because we pass query vectors to search functions
        return []


class VectorStoreService:
    def __init__(self, connection_string: str | None = None):
        # Explicitly build a synchronous connection string for LangChain
        if connection_string:
            self.connection_string = connection_string
        else:
            self.connection_string = f"postgresql+psycopg2://{settings.postgres_user}:{settings.postgres_password}@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
        
        self.collection_name = "knowledge_base_embeddings"
        
        # Ensure the database and extensions exist BEFORE LangChain initializes
        self.ensure_database_exists()
        
        with create_engine(self.connection_string.replace("+psycopg2", "")).begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        # Satisfy internal framework requirements using the dummy instance
        self.vector_store = PGVector(
            embeddings=PreComputedEmbeddings(),  
            collection_name=self.collection_name,
            connection=self.connection_string,
            use_jsonb=True,
        )

    def check_connection(self) -> bool:
        try:
            with SessionLocal() as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            logger.exception("VectorStoreService.check_connection failed")
            return False

    def ensure_database_exists(self) -> None:
        """Maintains your autocommit database initialization routine."""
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
        """Safely provisions extensions and registers standard LangChain vector schemas."""
        self.ensure_database_exists()
        
        # 1. Initialize pgvector extension safely inside your core engine
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            
        # 2. Instruct LangChain to instantiate its internal operational tables
        # (This generates langchain_pg_collection and langchain_pg_embedding schemas)
        self.vector_store.create_tables_if_not_exists()
        
        # 3. Maintain execution for any other application-level tables you define
        from app.db.base import Base
        Base.metadata.create_all(bind=engine)

    def upsert(self, chunks: List[Dict[str, Any]]) -> None:
        """Accepts pre-computed vectors and uploads them using LangChain's safe batch injection."""
        # We only need page content texts and their metadata dictionaries
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        embeddings: List[List[float]] = []
        
        for chunk in chunks:
            embedding = chunk.get("embedding")
            if not embedding or len(embedding) != settings.embedding_dimension:
                raise ValueError(f"Embedding dimension must be {settings.embedding_dimension}")
                
            texts.append(chunk.get("content", ""))
            metadatas.append({"source": chunk.get("source")})
            embeddings.append(embedding)

        if texts:
            # FIX: Call add_embeddings directly to bypass LangChain's kwargs naming conflict
            self.vector_store.add_embeddings(
                texts=texts,
                embeddings=embeddings,
                metadatas=metadatas
            )


    def similarity_search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
        """Executes vector distance operators natively without raw SQL string formatting."""
        if len(query_embedding) != settings.embedding_dimension:
            raise ValueError(f"Embedding dimension must be {settings.embedding_dimension}")

        # LangChain queries pgvector directly using the cosine distance operator (<->)
        results = self.vector_store.similarity_search_with_score_by_vector(
            embedding=query_embedding, 
            k=top_k
        )
        
        # Map fields seamlessly to your established structural schema
        return [
            {
                "content": doc.page_content, 
                "source": doc.metadata.get("source")
            } 
            for doc, score in results
        ]
