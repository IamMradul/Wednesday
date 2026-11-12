
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.database import get_db
from backend.app.models import Conversation

router = APIRouter()


class ConversationSummary(BaseModel):
    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


@router.get(
    "/conversations",
    response_model=list[ConversationSummary]
)
async def get_conversations(
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Conversation).order_by(
            Conversation.updated_at.desc()
        )
    )

    return result.scalars().all()
