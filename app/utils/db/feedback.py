import uuid
import json
from typing import List, Optional
from fastapi import HTTPException
from utils.db.db_connection import get_sqlite_connection
from schemas.feedback import FeedbackCreate, FeedbackResponse


async def create_feedback(feedback: FeedbackCreate) -> FeedbackResponse:
    """Create a new feedback entry"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        feedback_id = str(uuid.uuid4())

        await cursor.execute("""
            INSERT INTO feedback (id, user_id, username, agent_id, conversation_id, message_id, query, response, rating, category, comment, sources_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            feedback_id,
            feedback.user_id,
            feedback.username,
            feedback.agent_id,
            feedback.conversation_id,
            feedback.message_id,
            feedback.query,
            feedback.response,
            feedback.rating,
            feedback.category,
            feedback.comment,
            json.dumps(feedback.sources_used or []),
        ))

        await conn.commit()
        return await get_feedback_by_id(feedback_id)

    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating feedback: {str(e)}")
    finally:
        await conn.close()


async def get_feedback_by_id(feedback_id: str) -> FeedbackResponse:
    """Get feedback by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,))
        row = await cursor.fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Feedback not found")

        return _row_to_feedback_response(row)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving feedback: {str(e)}")
    finally:
        await conn.close()


async def get_all_feedback(
    agent_id: Optional[str] = None,
) -> List[FeedbackResponse]:
    """Get all feedback, optionally filtered by agent_id"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        if agent_id:
            await cursor.execute(
                "SELECT * FROM feedback WHERE agent_id = ? ORDER BY created_at DESC",
                (agent_id,),
            )
        else:
            await cursor.execute("SELECT * FROM feedback ORDER BY created_at DESC")

        rows = await cursor.fetchall()
        return [_row_to_feedback_response(row) for row in rows]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving feedback: {str(e)}")
    finally:
        await conn.close()


def _row_to_feedback_response(row) -> FeedbackResponse:
    """Convert database row to FeedbackResponse"""
    sources_used = row["sources_used"]
    try:
        sources_used = json.loads(sources_used) if sources_used else []
    except (json.JSONDecodeError, TypeError):
        sources_used = []

    return FeedbackResponse(
        id=row["id"],
        user_id=row["user_id"],
        username=row["username"],
        agent_id=row["agent_id"],
        conversation_id=row["conversation_id"],
        message_id=row["message_id"],
        query=row["query"],
        response=row["response"],
        rating=row["rating"],
        category=row["category"],
        comment=row["comment"],
        sources_used=sources_used,
        created_at=row["created_at"],
    )
