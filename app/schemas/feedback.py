from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel


class FeedbackCreate(BaseModel):
    user_id: str
    username: str
    agent_id: str
    conversation_id: str
    message_id: str
    query: str
    response: str
    rating: str  # "positive" or "negative"
    category: Optional[str] = None
    comment: Optional[str] = None
    sources_used: Optional[List[str]] = []


class FeedbackResponse(BaseModel):
    id: str
    user_id: str
    username: str
    agent_id: str
    conversation_id: str
    message_id: str
    query: str
    response: str
    rating: str
    category: Optional[str] = None
    comment: Optional[str] = None
    sources_used: Optional[List[str]] = []
    created_at: Optional[datetime] = None
