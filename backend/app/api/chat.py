
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.database import get_db
from backend.app.core.llm import ollama_client, MODEL_NAME
from backend.app.models import Conversation, Message

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    conversation_id: uuid.UUID | None = None


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    response: str


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db)
):
    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    # Find an existing conversation or create a new one.
    if request.conversation_id:
        result = await db.execute(
            select(Conversation).where(
                Conversation.id == request.conversation_id
            )
        )
        conversation = result.scalar_one_or_none()

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )

    else:
        conversation = Conversation(
            title=request.message[:60]
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)

    # Save the user's message.
    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content=request.message.strip()
    )

    db.add(user_message)
    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()

    # Retrieve the latest 20 messages.
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.desc())
        .limit(20)
    )

    history = list(reversed(result.scalars().all()))

    # Prepare conversation history for Ollama.
    messages = [
        {
            "role": message.role,
            "content": message.content
        }
        for message in history
    ]

    # Generate the assistant response.
    try:
        result = await ollama_client.chat(
            model=MODEL_NAME,
            messages=messages,
            stream=False
        )

        assistant_response = result.message.content

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"AI processing failed: {str(error)}"
        )

    # Save the assistant's response.
    assistant_message = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=assistant_response
    )

    db.add(assistant_message)
    conversation.updated_at = datetime.now(timezone.utc)

    await db.commit()

    return ChatResponse(
        conversation_id=conversation.id,
        response=assistant_response
    )
