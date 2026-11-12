import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from backend.app.api.chat import (
    SIMILARITY_THRESHOLD,
    retrieve_relevant_memories,
)
from backend.app.models import Memory


@pytest.mark.asyncio
async def test_retrieve_relevant_memories_success():
    fake_db = AsyncMock()
    fake_mem = Memory(
        id=uuid.uuid4(),
        category="project",
        content="My project is called Wednesday",
        importance=4,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    # Mock row tuple: (memory, similarity)
    mock_result = MagicMock()
    mock_result.all.return_value = [(fake_mem, 0.85)]
    fake_db.execute.return_value = mock_result

    with patch(
        "backend.app.api.chat.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        memories = await retrieve_relevant_memories("What is my project?", fake_db)
        assert len(memories) == 1
        assert memories[0] == "My project is called Wednesday"


@pytest.mark.asyncio
async def test_retrieve_relevant_memories_graceful_fallback_on_error():
    fake_db = AsyncMock()
    fake_db.execute.side_effect = RuntimeError("Database connection lost")

    with patch(
        "backend.app.api.chat.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        memories = await retrieve_relevant_memories("Test query", fake_db)
        # Must catch exception and return empty list
        assert memories == []


@pytest.mark.asyncio
async def test_retrieve_relevant_memories_embedding_failure():
    fake_db = AsyncMock()

    with patch(
        "backend.app.api.chat.embed_query",
        side_effect=RuntimeError("Ollama offline"),
    ):
        memories = await retrieve_relevant_memories("Test query", fake_db)
        assert memories == []

