from typing import List

from pydantic import BaseModel, Field


class KnowledgeIngestResponse(BaseModel):
    files: List[str] = Field(default_factory=list, description="Files discovered in the knowledge base directory")
