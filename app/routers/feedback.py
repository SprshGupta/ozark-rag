from typing import List, Optional
from fastapi import APIRouter, Query
from schemas.feedback import FeedbackCreate, FeedbackResponse
from utils.db import feedback as feedback_db

router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("/create", response_model=FeedbackResponse, status_code=201)
async def create_feedback(feedback: FeedbackCreate):
    """Submit feedback for an agent interaction"""
    return await feedback_db.create_feedback(feedback)


@router.get("/list", response_model=List[FeedbackResponse])
async def list_feedback(
    agent_id: Optional[str] = Query(default=None, description="Filter by agent ID"),
):
    """Get all feedback, optionally filtered by agent_id"""
    return await feedback_db.get_all_feedback(agent_id=agent_id)


@router.get("/list/{feedback_id}", response_model=FeedbackResponse)
async def get_feedback(feedback_id: str):
    """Get a single feedback entry by ID"""
    return await feedback_db.get_feedback_by_id(feedback_id)
