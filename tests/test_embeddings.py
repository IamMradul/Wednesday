import pytest
from unittest.mock import AsyncMock, patch
from ollama import ResponseError

from backend.app.core.embeddings import (
    DOCUMENT_PREFIX,
    EMBED_DIMENSION,
    EMBED_MODEL_NAME,
    QUERY_PREFIX,
    embed_document,
    embed_query,
    embed_text,
)


@pytest.mark.asyncio
async def test_embed_text_empty_raises_value_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        await embed_text("")


@pytest.mark.asyncio
async def test_embed_document_prefix():
    fake_vector = [0.1] * EMBED_DIMENSION
    mock_response = AsyncMock()
    mock_response.embeddings = [fake_vector]

    with patch("backend.app.core.embeddings.ollama_client.embed", new_callable=AsyncMock) as mock_embed:
        mock_embed.return_value = mock_response

        res = await embed_document("User loves Python")
        assert len(res) == EMBED_DIMENSION
        mock_embed.assert_awaited_once_with(
            model=EMBED_MODEL_NAME,
            input=f"{DOCUMENT_PREFIX}User loves Python",
        )


@pytest.mark.asyncio
async def test_embed_query_prefix():
    fake_vector = [0.2] * EMBED_DIMENSION
    mock_response = AsyncMock()
    mock_response.embeddings = [fake_vector]

    with patch("backend.app.core.embeddings.ollama_client.embed", new_callable=AsyncMock) as mock_embed:
        mock_embed.return_value = mock_response

        res = await embed_query("What does user love?")
        assert len(res) == EMBED_DIMENSION
        mock_embed.assert_awaited_once_with(
            model=EMBED_MODEL_NAME,
            input=f"{QUERY_PREFIX}What does user love?",
        )


@pytest.mark.asyncio
async def test_embed_fallback_to_embeddings():
    fake_vector = [0.3] * EMBED_DIMENSION
    mock_fallback_resp = AsyncMock()
    mock_fallback_resp.embedding = fake_vector

    with patch(
        "backend.app.core.embeddings.ollama_client.embed",
        side_effect=TypeError("embed not supported"),
    ), patch(
        "backend.app.core.embeddings.ollama_client.embeddings",
        new_callable=AsyncMock,
    ) as mock_embeddings:
        mock_embeddings.return_value = mock_fallback_resp

        res = await embed_text("Test fallback")
        assert len(res) == EMBED_DIMENSION
        mock_embeddings.assert_awaited_once_with(
            model=EMBED_MODEL_NAME,
            prompt="Test fallback",
        )


@pytest.mark.asyncio
async def test_embed_missing_model_raises_clear_error():
    err = ResponseError("model not found")
    err.status_code = 404

    with patch(
        "backend.app.core.embeddings.ollama_client.embed",
        side_effect=err,
    ):
        with pytest.raises(RuntimeError, match="ollama pull"):
            await embed_text("Some text")

