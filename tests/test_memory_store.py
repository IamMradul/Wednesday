import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from backend.app.core.memory_extractor import CandidateMemory
from backend.app.core.memory_store import (
    DUPLICATE_THRESHOLD,
    RECONCILE_THRESHOLD,
    reconcile_candidate_with_memories,
    store_candidate_memories,
)
from backend.app.models import Memory


def create_test_memory(content: str, category: str = "personal", mem_id: uuid.UUID = None) -> Memory:
    return Memory(
        id=mem_id or uuid.uuid4(),
        category=category,
        content=content,
        importance=3,
        source="user_stated",
        superseded_by=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


@pytest.mark.asyncio
async def test_reconcile_replace_action():
    old_id = uuid.uuid4()
    old_mem = create_test_memory("Lives in Lucknow", mem_id=old_id)
    candidate = CandidateMemory(category="personal", content="Lives in Delhi", importance=4)

    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "action": "replace",
        "replaces_id": str(old_id),
    })

    with patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        action, replaces_id = await reconcile_candidate_with_memories(
            candidate=candidate,
            related_memories=[old_mem],
            user_message="I moved to Delhi",
        )
        assert action == "replace"
        assert replaces_id == old_id


@pytest.mark.asyncio
async def test_reconcile_additive_cue_guard_downgrades_to_add():
    old_id = uuid.uuid4()
    old_mem = create_test_memory("Uses Brave as browser", mem_id=old_id)
    candidate = CandidateMemory(category="preference", content="Also uses Firefox for testing", importance=3)

    mock_resp = MagicMock()
    # Even if model erroneously proposed replace
    mock_resp.message.content = json.dumps({
        "action": "replace",
        "replaces_id": str(old_id),
    })

    with patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        # User message contains additive cue "also"
        action, replaces_id = await reconcile_candidate_with_memories(
            candidate=candidate,
            related_memories=[old_mem],
            user_message="I also use Firefox for testing websites",
        )
        assert action == "add"
        assert replaces_id is None


def test_has_additive_cue_patterns():
    from backend.app.core.memory_store import has_additive_cue

    assert has_additive_cue("I also use Firefox")
    assert has_additive_cue("I use Go too")
    assert has_additive_cue("I use iPad as well")
    assert has_additive_cue("In addition, I use Safari")
    assert has_additive_cue("Sometimes I code in Rust")
    assert not has_additive_cue("I moved to Mumbai")
    assert not has_additive_cue("I switched to Neovim")


@pytest.mark.asyncio
async def test_reconcile_invalid_replaces_id_falls_back_to_add():
    old_id = uuid.uuid4()
    old_mem = create_test_memory("Lives in Lucknow", mem_id=old_id)
    candidate = CandidateMemory(category="personal", content="Lives in Delhi", importance=4)

    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "action": "replace",
        "replaces_id": str(uuid.uuid4()),  # Not in related_memories
    })

    with patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        action, replaces_id = await reconcile_candidate_with_memories(
            candidate=candidate,
            related_memories=[old_mem],
        )
        assert action == "add"
        assert replaces_id is None


@pytest.mark.asyncio
async def test_reconcile_model_failure_falls_back_to_add():
    old_mem = create_test_memory("Lives in Lucknow")
    candidate = CandidateMemory(category="personal", content="Lives in Delhi", importance=4)

    with patch(
        "backend.app.core.memory_store.ollama_client.chat",
        side_effect=RuntimeError("Ollama failed"),
    ):
        action, replaces_id = await reconcile_candidate_with_memories(
            candidate=candidate,
            related_memories=[old_mem],
        )
        assert action == "add"
        assert replaces_id is None


@pytest.mark.asyncio
async def test_store_replaces_old_memory():
    conv_id = uuid.uuid4()
    old_id = uuid.uuid4()
    new_id = uuid.uuid4()
    old_mem = create_test_memory("Lives in Lucknow", mem_id=old_id)

    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()

    async def fake_flush():
        pass

    async def fake_refresh(mem):
        pass

    mock_db.flush = AsyncMock(side_effect=fake_flush)
    mock_db.refresh = AsyncMock(side_effect=fake_refresh)

    # DB returns old_mem with similarity 0.72 (between 0.55 and 0.85)
    mock_res = MagicMock()
    mock_res.all.return_value = [(old_mem, 0.72)]
    mock_db.execute = AsyncMock(return_value=mock_res)

    candidate = CandidateMemory(category="personal", content="Lives in Delhi", importance=4)

    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "action": "replace",
        "replaces_id": str(old_id),
    })

    with patch(
        "backend.app.core.memory_store.embed_document",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ), patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        stored = await store_candidate_memories(
            candidates=[candidate],
            conversation_id=conv_id,
            db=mock_db,
        )

        assert len(stored) == 1
        new_mem = stored[0]
        assert new_mem.content == "Lives in Delhi"
        assert new_mem.superseded_by is None
        # Old memory is superseded by the new memory
        assert old_mem.superseded_by == new_mem.id
        mock_db.commit.assert_awaited()


@pytest.mark.asyncio
async def test_store_skip_action():
    conv_id = uuid.uuid4()
    old_mem = create_test_memory("Likes coffee")

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()

    mock_res = MagicMock()
    mock_res.all.return_value = [(old_mem, 0.65)]
    mock_db.execute = AsyncMock(return_value=mock_res)

    candidate = CandidateMemory(category="preference", content="Drinks coffee", importance=3)

    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "action": "skip",
        "replaces_id": None,
    })

    with patch(
        "backend.app.core.memory_store.embed_document",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ), patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        stored = await store_candidate_memories(
            candidates=[candidate],
            conversation_id=conv_id,
            db=mock_db,
        )

        assert len(stored) == 0
        assert old_mem.superseded_by is None


def test_normalize_memory_text():
    from backend.app.core.memory_store import normalize_memory_text

    assert normalize_memory_text("I use Brave as my browser.") == "i use brave as my browser"
    assert normalize_memory_text("  Uses   VS  Code!  ") == "uses vs code"
    assert normalize_memory_text("Hello, World?!") == "hello world"


@pytest.mark.asyncio
async def test_store_similarity_088_reaches_reconciler():
    """Similarity 0.88 is below EXACT_DUPLICATE_THRESHOLD (0.97) and must reach the reconciler."""
    conv_id = uuid.uuid4()
    old_id = uuid.uuid4()
    old_mem = create_test_memory("I use Brave as my browser", mem_id=old_id)

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.flush = AsyncMock()
    mock_db.refresh = AsyncMock()

    mock_res = MagicMock()
    mock_res.all.return_value = [(old_mem, 0.88)]
    mock_db.execute = AsyncMock(return_value=mock_res)

    candidate = CandidateMemory(
        category="preference",
        content="Switched from Brave to Edge as main browser",
        importance=4,
    )

    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "action": "replace",
        "replaces_id": str(old_id),
    })

    with patch(
        "backend.app.core.memory_store.embed_document",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ), patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ) as mock_chat:
        stored = await store_candidate_memories(
            candidates=[candidate],
            conversation_id=conv_id,
            db=mock_db,
            user_message="I switched from Brave to Edge as my main browser",
        )

        # Reconciler was reached and executed
        mock_chat.assert_awaited_once()
        assert len(stored) == 1
        assert stored[0].content == "Switched from Brave to Edge as main browser"
        assert old_mem.superseded_by == stored[0].id


@pytest.mark.asyncio
async def test_store_similarity_099_skips_without_llm():
    """Similarity 0.99 (>= 0.97) must skip as exact duplicate without calling the reconciler."""
    conv_id = uuid.uuid4()
    old_mem = create_test_memory("I use Brave as my browser")

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()

    mock_res = MagicMock()
    mock_res.all.return_value = [(old_mem, 0.99)]
    mock_db.execute = AsyncMock(return_value=mock_res)

    candidate = CandidateMemory(
        category="preference",
        content="I use Brave as my everyday browser",
        importance=4,
    )

    with patch(
        "backend.app.core.memory_store.embed_document",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ), patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        stored = await store_candidate_memories(
            candidates=[candidate],
            conversation_id=conv_id,
            db=mock_db,
        )

        assert len(stored) == 0
        mock_chat.assert_not_called()
        mock_db.commit.assert_awaited()


@pytest.mark.asyncio
async def test_store_identical_normalized_text_skips_without_llm():
    """Identical normalized text (lowercased, punctuation stripped, whitespace collapsed) must skip without calling LLM."""
    conv_id = uuid.uuid4()
    old_mem = create_test_memory("I use Brave as my browser.")

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()

    # Even with similarity below 0.97 (e.g. 0.85)
    mock_res = MagicMock()
    mock_res.all.return_value = [(old_mem, 0.85)]
    mock_db.execute = AsyncMock(return_value=mock_res)

    candidate = CandidateMemory(
        category="preference",
        content="  i use brave as my browser!  ",
        importance=4,
    )

    with patch(
        "backend.app.core.memory_store.embed_document",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ), patch(
        "backend.app.core.memory_store.ollama_client.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        stored = await store_candidate_memories(
            candidates=[candidate],
            conversation_id=conv_id,
            db=mock_db,
        )

        assert len(stored) == 0
        mock_chat.assert_not_called()
        mock_db.commit.assert_awaited()
