import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from backend.app.core.memory_extractor import (
    ALLOWED_CATEGORIES,
    CandidateMemory,
    extract_memories,
    looks_like_secret,
    sanitize_candidate,
)


def test_sanitize_candidate_valid():
    item = {
        "category": "work",
        "content": "Works as a data analyst in Delhi",
        "importance": 4,
    }
    result = sanitize_candidate(item)
    assert result is not None
    assert result.category == "work"
    assert result.content == "Works as a data analyst in Delhi"
    assert result.importance == 4


def test_sanitize_candidate_too_short():
    item = {"category": "personal", "content": "Likes", "importance": 3}
    assert sanitize_candidate(item) is None


def test_sanitize_candidate_too_long():
    item = {"category": "personal", "content": "a" * 205, "importance": 3}
    assert sanitize_candidate(item) is None


def test_sanitize_candidate_secret_dropped():
    item1 = {"category": "personal", "content": "My password is SuperSecretPass123", "importance": 5}
    assert sanitize_candidate(item1) is None

    item2 = {"category": "work", "content": "API key: sk-abcdef1234567890abcdef1234567890", "importance": 4}
    assert sanitize_candidate(item2) is None

    item3 = {"category": "personal", "content": "Credit card: 4111 2222 3333 4444", "importance": 3}
    assert sanitize_candidate(item3) is None

    item4 = {"category": "personal", "content": "OTP is 123456", "importance": 3}
    assert sanitize_candidate(item4) is None


def test_sanitize_candidate_bad_category_mapped_to_other():
    item = {"category": "random_unknown_cat", "content": "Plays chess on weekends", "importance": 3}
    res = sanitize_candidate(item)
    assert res is not None
    assert res.category == "other"


def test_sanitize_candidate_importance_clamped():
    item_high = {"category": "goal", "content": "Wants to learn Rust programming", "importance": 10}
    res_high = sanitize_candidate(item_high)
    assert res_high.importance == 5

    item_low = {"category": "goal", "content": "Wants to learn Rust programming", "importance": -2}
    res_low = sanitize_candidate(item_low)
    assert res_low.importance == 1


@pytest.mark.asyncio
async def test_extract_memories_valid_json():
    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "memories": [
            {"category": "personal", "content": "Lives in Delhi", "importance": 4},
            {"category": "work", "content": "Works as a data analyst", "importance": 4},
        ]
    })

    with patch(
        "backend.app.core.memory_extractor.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        candidates = await extract_memories("I just moved to Delhi and I work as a data analyst")
        assert len(candidates) == 2
        assert candidates[0].content == "Lives in Delhi"
        assert candidates[1].content == "Works as a data analyst"


@pytest.mark.asyncio
async def test_extract_memories_capped_at_three():
    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "memories": [
            {"category": "personal", "content": "Fact number one here", "importance": 3},
            {"category": "personal", "content": "Fact number two here", "importance": 3},
            {"category": "personal", "content": "Fact number three here", "importance": 3},
            {"category": "personal", "content": "Fact number four here", "importance": 3},
            {"category": "personal", "content": "Fact number five here", "importance": 3},
        ]
    })

    with patch(
        "backend.app.core.memory_extractor.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        candidates = await extract_memories("Lots of facts stated")
        assert len(candidates) == 3


@pytest.mark.asyncio
async def test_extract_memories_empty_list():
    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({"memories": []})

    with patch(
        "backend.app.core.memory_extractor.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        candidates = await extract_memories("What is 2+2?")
        assert candidates == []


@pytest.mark.asyncio
async def test_extract_memories_invalid_json():
    mock_resp = MagicMock()
    mock_resp.message.content = "Not a json response"

    with patch(
        "backend.app.core.memory_extractor.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        candidates = await extract_memories("Hello world")
        assert candidates == []


@pytest.mark.asyncio
async def test_extract_memories_model_error_handled_gracefully():
    with patch(
        "backend.app.core.memory_extractor.ollama_client.chat",
        side_effect=RuntimeError("Ollama server unreachable"),
    ):
        candidates = await extract_memories("Hello world")
        assert candidates == []


@pytest.mark.asyncio
async def test_extract_memories_preserves_qualifier():
    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps({
        "memories": [
            {"category": "preference", "content": "Also uses Firefox for testing websites", "importance": 3}
        ]
    })

    with patch(
        "backend.app.core.memory_extractor.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        candidates = await extract_memories("I also use Firefox for testing websites")
        assert len(candidates) == 1
        assert "Also" in candidates[0].content
        assert "testing websites" in candidates[0].content

