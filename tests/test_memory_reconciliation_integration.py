import json
import uuid
from unittest.mock import AsyncMock, patch
import pytest
from sqlalchemy import select, text

from backend.app.core.database import AsyncSessionLocal
from backend.app.core.memory_extractor import CandidateMemory
from backend.app.core.memory_store import store_candidate_memories
from backend.app.models import Memory


def generate_similar_vectors():
    """Generate two 768-dimensional vectors with cosine similarity of exactly 0.70."""
    v1 = [0.0] * 768
    v2 = [0.0] * 768
    for i in range(500):
        v1[i] = 1.0
    for i in range(350):
        v2[i] = 1.0
    for i in range(500, 650):
        v2[i] = 1.0
    return v1, v2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_reconciliation_replace_end_to_end_real_db():
    """
    End-to-end integration test against the real PostgreSQL database.
    Tests that the 'replace' path properly flushes new_memory before updating old_memory.superseded_by,
    avoiding ForeignKeyViolationError fk_memories_superseded_by_memories.
    Uses unique test data and completely cleans up in a finally block.
    """
    v1, v2 = generate_similar_vectors()
    unique_key = uuid.uuid4().hex[:8]
    old_id = uuid.uuid4()
    old_content = f"Test user lives in OldCity_{unique_key}"
    new_content = f"Test user lives in NewCity_{unique_key}"

    old_mem = Memory(
        id=old_id,
        category="personal",
        content=old_content,
        importance=3,
        source="user_stated",
        embedding=v1,
        superseded_by=None,
    )

    created_ids = [old_id]

    async with AsyncSessionLocal() as session:
        session.add(old_mem)
        await session.commit()

    try:
        candidate = CandidateMemory(
            category="personal",
            content=new_content,
            importance=4,
        )

        mock_resp = AsyncMock()
        mock_resp.message.content = json.dumps({
            "action": "replace",
            "replaces_id": str(old_id),
        })

        async with AsyncSessionLocal() as session:
            with patch(
                "backend.app.core.memory_store.embed_document",
                new_callable=AsyncMock,
                return_value=v2,
            ), patch(
                "backend.app.core.memory_store.ollama_client.chat",
                new_callable=AsyncMock,
                return_value=mock_resp,
            ):
                stored = await store_candidate_memories(
                    candidates=[candidate],
                    conversation_id=None,
                    db=session,
                )

                assert len(stored) == 1
                new_mem = stored[0]
                created_ids.append(new_mem.id)

        # Query database directly to confirm state
        async with AsyncSessionLocal() as session:
            old_result = await session.execute(
                select(Memory).where(Memory.id == old_id)
            )
            old_in_db = old_result.scalar_one()

            new_result = await session.execute(
                select(Memory).where(Memory.id == new_mem.id)
            )
            new_in_db = new_result.scalar_one()

            # The old memory must point to the new memory
            assert old_in_db.superseded_by == new_in_db.id
            # The new memory must be active
            assert new_in_db.superseded_by is None
            assert new_in_db.content == new_content

    finally:
        # Clean up database records
        async with AsyncSessionLocal() as cleanup_session:
            await cleanup_session.execute(
                text("UPDATE memories SET superseded_by = NULL WHERE id = :old_id"),
                {"old_id": old_id},
            )
            for cid in created_ids:
                await cleanup_session.execute(
                    text("DELETE FROM memories WHERE id = :cid"),
                    {"cid": cid},
                )
            await cleanup_session.commit()

