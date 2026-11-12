import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from backend.app.api.chat import (
    RELATIVE_MARGIN,
    SIMILARITY_THRESHOLD,
    retrieve_relevant_memories,
)
from backend.app.models import Memory


def create_mock_memory(content: str, importance: int = 3, superseded_by: uuid.UUID = None) -> Memory:
    return Memory(
        id=uuid.uuid4(),
        category="general",
        content=content,
        importance=importance,
        superseded_by=superseded_by,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


@pytest.mark.asyncio
async def test_retrieve_memories_relative_cutoff_drops_weaker():
    """
    (a) A single strong match (0.85) plus a weaker one above the floor (0.70):
    Floor is 0.62. Top is 0.85. Cutoff is 0.85 - 0.10 = 0.75.
    0.70 is above the 0.62 floor but below the 0.75 cutoff, so only the strong match is returned.
    """
    fake_db = AsyncMock()
    strong_mem = create_mock_memory("My project is called Wednesday")
    weak_mem = create_mock_memory("Wednesday is the middle of the week")

    mock_result = MagicMock()
    mock_result.all.return_value = [
        (strong_mem, 0.85),
        (weak_mem, 0.70),
    ]
    fake_db.execute.return_value = mock_result

    with patch(
        "backend.app.api.chat.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        memories = await retrieve_relevant_memories("What is my project?", fake_db)
        assert len(memories) == 1
        assert memories[0] == "My project is called Wednesday"

        # Verify SQL query checks superseded_by IS NULL
        called_stmt = fake_db.execute.call_args[0][0]
        compiled_sql = str(called_stmt)
        assert "memories.superseded_by IS NULL" in compiled_sql


@pytest.mark.asyncio
async def test_retrieve_memories_several_close_scores_all_returned():
    """
    (b) Several close scores (0.88, 0.84, 0.80):
    Floor is 0.62. Top is 0.88. Cutoff is 0.88 - 0.10 = 0.78.
    All scores (0.88, 0.84, 0.80) are >= 0.78, so all are returned.
    """
    fake_db = AsyncMock()
    mem1 = create_mock_memory("Fact 1")
    mem2 = create_mock_memory("Fact 2")
    mem3 = create_mock_memory("Fact 3")

    mock_result = MagicMock()
    mock_result.all.return_value = [
        (mem1, 0.88),
        (mem2, 0.84),
        (mem3, 0.80),
    ]
    fake_db.execute.return_value = mock_result

    with patch(
        "backend.app.api.chat.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        memories = await retrieve_relevant_memories("Query", fake_db)
        assert len(memories) == 3
        assert memories == ["Fact 1", "Fact 2", "Fact 3"]


@pytest.mark.asyncio
async def test_retrieve_memories_everything_below_floor_returns_empty():
    """
    (c) Everything below the floor:
    In PostgreSQL the SQL query has `WHERE similarity >= 0.62`, which returns 0 rows.
    Even if candidates are empty, returns an empty list without error.
    """
    fake_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.all.return_value = []
    fake_db.execute.return_value = mock_result

    with patch(
        "backend.app.api.chat.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        memories = await retrieve_relevant_memories("Completely irrelevant query", fake_db)
        assert memories == []


@pytest.mark.asyncio
async def test_retrieve_relevant_memories_graceful_fallback_on_db_error():
    fake_db = AsyncMock()
    fake_db.execute.side_effect = RuntimeError("Database connection lost")

    with patch(
        "backend.app.api.chat.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        memories = await retrieve_relevant_memories("Test query", fake_db)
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


def test_constants():
    assert SIMILARITY_THRESHOLD == 0.62
    assert RELATIVE_MARGIN == 0.10
