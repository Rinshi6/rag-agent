from typing import List, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role, such as user or assistant")
    content: str = Field(..., description="Message content", min_length=1, max_length=4000)


MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_TURNS = 20


class ChatRequest(BaseModel):
    message: str = Field(..., description="The user message", min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: Optional[str] = Field(default=None, description="Optional conversation session id")
    history: List[ChatMessage] = Field(default_factory=list, description="Previous conversation turns", max_length=MAX_HISTORY_TURNS)




class ChatResponse(BaseModel):
    answer: str = Field(..., description="Generated assistant answer")
    session_id: str = Field(..., description="Conversation session id")
    sources: List[str] = Field(default_factory=list, description="Retrieved source references")
