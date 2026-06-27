from typing import List, Optional

from pydantic import BaseModel, Field


class VectorStoreUpsertRequest(BaseModel):
    chunks: List[dict] = Field(default_factory=list, description="Chunk payloads to store")


class VectorStoreSearchRequest(BaseModel):
    query_embedding: List[float] = Field(..., description="Embedding vector for the query")
    top_k: Optional[int] = Field(default=3, description="Number of nearest neighbors to return")
