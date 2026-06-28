from typing import List, Optional

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: str = Field(..., description="Turn role, e.g. user or assistant")
    content: str = Field(..., min_length=1, max_length=4000)


class SessionListItem(BaseModel):
    session_id: str
    last_message_at: Optional[str] = None


class SessionLoadResponse(BaseModel):
    session_id: str
    history: List[ChatTurn] = []

