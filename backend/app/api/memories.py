import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.auth import verify_api_token
from backend.app.core.database import get_db
from backend.app.core.embeddings import embed_document, embed_query
from backend.app.models import Conversation, Memory

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/memories",
    tags=["memories"],
    dependencies=[Depends(verify_api_token)],
)


ALLOWED_SOURCES = {"user_stated", "inferred", "external", "manual"}


# --- Schemas ---

class MemoryCreate(BaseModel):
    category: str = Field(..., min_length=1, max_length=100)
    content: str = Field(..., min_length=1)
    importance: int = Field(default=3, ge=1, le=5)
    source: str = Field(default="manual", pattern="^(user_stated|inferred|external|manual)$")
    source_conversation_id: Optional[uuid.UUID] = None


class MemoryUpdate(BaseModel):
    category: Optional[str] = Field(default=None, min_length=1, max_length=100)
    content: Optional[str] = Field(default=None, min_length=1)
    importance: Optional[int] = Field(default=None, ge=1, le=5)
    source: Optional[str] = Field(default=None, pattern="^(user_stated|inferred|external|manual)$")


class MemoryResponse(BaseModel):
    id: uuid.UUID
    category: str
    content: str
    importance: int
    source: str
    source_conversation_id: Optional[uuid.UUID]
    superseded_by: Optional[uuid.UUID] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = Field(default=5, ge=1, le=50)


class MemorySearchResult(BaseModel):
    id: uuid.UUID
    category: str
    content: str
    importance: int
    source: str
    source_conversation_id: Optional[uuid.UUID]
    superseded_by: Optional[uuid.UUID] = None
    created_at: datetime
    updated_at: datetime
    similarity: float

    model_config = ConfigDict(from_attributes=True)


# --- Endpoints ---

@router.post("", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED)
async def create_memory(
    request: MemoryCreate,
    db: AsyncSession = Depends(get_db),
):
    stripped_category = request.category.strip()
    stripped_content = request.content.strip()

    if not stripped_category:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Category cannot be empty",
        )
    if not stripped_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content cannot be empty",
        )

    # Validate source conversation if specified
    if request.source_conversation_id:
        conv_result = await db.execute(
            select(Conversation).where(Conversation.id == request.source_conversation_id)
        )
        if conv_result.scalar_one_or_none() is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Source conversation not found",
            )

    try:
        embedding = await embed_document(stripped_content)
    except Exception as error:
        logger.error("Failed to generate memory embedding: %s", error)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Embedding generation failed: {str(error)}",
        )

    memory = Memory(
        category=stripped_category,
        content=stripped_content,
        importance=request.importance,
        source=request.source,
        embedding=embedding,
        source_conversation_id=request.source_conversation_id,
    )
    db.add(memory)
    await db.commit()
    await db.refresh(memory)
    return memory


@router.get("", response_model=List[MemoryResponse])
async def list_memories(
    category: Optional[str] = Query(default=None),
    include_superseded: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    query = select(Memory).order_by(Memory.created_at.desc()).limit(limit).offset(offset)
    if not include_superseded:
        query = query.where(Memory.superseded_by.is_(None))
    if category:
        query = query.where(Memory.category == category.strip())

    result = await db.execute(query)
    memories = result.scalars().all()
    return list(memories)


@router.get("/{memory_id}", response_model=MemoryResponse)
async def get_memory(
    memory_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Memory).where(Memory.id == memory_id))
    memory = result.scalar_one_or_none()
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Memory not found",
        )
    return memory


@router.patch("/{memory_id}", response_model=MemoryResponse)
async def update_memory(
    memory_id: uuid.UUID,
    request: MemoryUpdate,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Memory).where(Memory.id == memory_id))
    memory = result.scalar_one_or_none()
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Memory not found",
        )

    if request.category is not None:
        stripped_category = request.category.strip()
        if not stripped_category:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Category cannot be empty",
            )
        memory.category = stripped_category

    if request.importance is not None:
        memory.importance = request.importance

    if request.source is not None:
        memory.source = request.source

    if request.content is not None:
        stripped_content = request.content.strip()
        if not stripped_content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Content cannot be empty",
            )
        if stripped_content != memory.content:
            try:
                new_embedding = await embed_document(stripped_content)
                memory.embedding = new_embedding
            except Exception as error:
                logger.error("Failed to re-embed memory content: %s", error)
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Embedding generation failed: {str(error)}",
                )
            memory.content = stripped_content

    memory.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(memory)
    return memory


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Memory).where(Memory.id == memory_id))
    memory = result.scalar_one_or_none()
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Memory not found",
        )

    await db.delete(memory)
    await db.commit()
    return None


@router.post("/search", response_model=List[MemorySearchResult])
async def search_memories(
    request: MemorySearchRequest,
    db: AsyncSession = Depends(get_db),
):
    stripped_query = request.query.strip()
    if not stripped_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty",
        )

    try:
        query_vec = await embed_query(stripped_query)
    except Exception as error:
        logger.error("Failed to embed search query: %s", error)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Embedding query failed: {str(error)}",
        )

    # Cosine distance in pgvector: <=>
    # Cosine similarity = 1 - cosine_distance
    distance_expr = Memory.embedding.cosine_distance(query_vec)
    similarity_expr = (1.0 - distance_expr).label("similarity")

    query = (
        select(Memory, similarity_expr)
        .where(Memory.superseded_by.is_(None))
        .order_by(distance_expr.asc())
        .limit(request.limit)
    )

    result = await db.execute(query)
    rows = result.all()

    search_results = []
    for memory, similarity in rows:
        search_results.append(
            MemorySearchResult(
                id=memory.id,
                category=memory.category,
                content=memory.content,
                importance=memory.importance,
                source=memory.source,
                source_conversation_id=memory.source_conversation_id,
                superseded_by=memory.superseded_by,
                created_at=memory.created_at,
                updated_at=memory.updated_at,
                similarity=float(similarity),
            )
        )

    return search_results

