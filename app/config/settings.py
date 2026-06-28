import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(override=True)


class Settings(BaseModel):
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "dev"))
    app_name: str = Field(default_factory=lambda: os.getenv("APP_NAME", "voice-rag-agent"))
    debug: bool = Field(default_factory=lambda: os.getenv("DEBUG", "true").lower() == "true")

    # RAG retrieval mode: "pgvector" (requires Postgres/pgvector) or "in_memory"
    rag_retrieval_mode: str = Field(
        default_factory=lambda: os.getenv("RAG_RETRIEVAL_MODE", "").strip()
        or ("pgvector" if os.getenv("POSTGRES_HOST") else "in_memory")
    )



    stt_provider: str = Field(default_factory=lambda: os.getenv("STT_PROVIDER", "faster_whisper"))
    tts_provider: str = Field(default_factory=lambda: os.getenv("TTS_PROVIDER", "piper"))
    embedding_provider: str = Field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "sentence_transformers"))
    embedding_dimension: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "384")))
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai"))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    mlflow_tracking_uri: str = Field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns"))
    mlflow_experiment_name: str = Field(default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "voice-rag-agent"))

    # Logging
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    log_dir: str = Field(default_factory=lambda: os.getenv("LOG_DIR", str(Path(__file__).resolve().parents[2] / "logs")))


    postgres_host: str = Field(default_factory=lambda: os.getenv("POSTGRES_HOST", "localhost"))
    postgres_port: int = Field(default_factory=lambda: int(os.getenv("POSTGRES_PORT", "5432")))
    postgres_db: str = Field(default_factory=lambda: os.getenv("POSTGRES_DB", "voice_rag"))
    postgres_user: str = Field(default_factory=lambda: os.getenv("POSTGRES_USER", "postgres"))
    postgres_password: str = Field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", "postgres"))
    database_url: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", "postgresql://postgres:admin123@localhost:5432/voice_rag"))


settings = Settings()
