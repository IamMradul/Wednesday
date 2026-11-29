import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.api.chat import INJECTED_MEMORIES_HEADER, run_background_memory_extraction
from backend.app.core.database import get_db
from backend.app.main import app
from backend.app.models import Conversation, Message


TEST_TOKEN = "test_chat_auth_token_123"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture(autouse=True)
def set_test_token(monkeypatch):
    monkeypatch.setenv("API_TOKEN", TEST_TOKEN)


@pytest.mark.asyncio
async def test_chat_injects_memories_as_system_message():
    conv_id = uuid.uuid4()
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    conversation = Conversation(
        id=conv_id,
        title="Test conversation",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    conv_res = MagicMock()
    conv_res.scalar_one_or_none.return_value = conversation

    hist_msg = Message(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        role="user",
        content="What is my project called?",
        created_at=datetime.now(timezone.utc),
    )
    hist_res = MagicMock()
    hist_res.scalars.return_value.all.return_value = [hist_msg]

    mock_db.execute = AsyncMock(side_effect=[conv_res, hist_res])

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    mock_ollama_resp = MagicMock()
    mock_ollama_resp.message.content = "Your project is called Wednesday."

    with patch(
        "backend.app.api.chat.retrieve_relevant_memories",
        new_callable=AsyncMock,
        return_value=["My project is called Wednesday"],
    ) as mock_retrieve, patch(
        "backend.app.api.chat.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_ollama_resp,
    ) as mock_chat, patch(
        "backend.app.api.chat.run_background_memory_extraction",
        new_callable=AsyncMock,
    ) as mock_bg_extract:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            response = await client.post(
                "/chat",
                json={
                    "conversation_id": str(conv_id),
                    "message": "What is my project called?",
                },
                headers=AUTH_HEADERS,
            )

        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Your project is called Wednesday."

        mock_retrieve.assert_awaited_once()

        called_kwargs = mock_chat.await_args.kwargs
        messages_sent = called_kwargs["messages"]
        assert len(messages_sent) == 2
        assert messages_sent[0]["role"] == "system"
        # Check updated header and user-attributed memory format
        assert INJECTED_MEMORIES_HEADER in messages_sent[0]["content"]
        assert "- The user: My project is called Wednesday" in messages_sent[0]["content"]
        assert messages_sent[1]["role"] == "user"

        # Verify background extraction was scheduled (message >= 15 chars)
        mock_bg_extract.assert_awaited_once_with(
            user_message="What is my project called?",
            conversation_id=conv_id,
        )

        added_objects = [call.args[0] for call in mock_db.add.call_args_list]
        for obj in added_objects:
            if isinstance(obj, Message):
                assert obj.role != "system"

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_skips_extraction_for_short_message():
    conv_id = uuid.uuid4()
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    conversation = Conversation(
        id=conv_id,
        title="Test",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    conv_res = MagicMock()
    conv_res.scalar_one_or_none.return_value = conversation

    hist_res = MagicMock()
    hist_res.scalars.return_value.all.return_value = []

    mock_db.execute = AsyncMock(side_effect=[conv_res, hist_res])

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    mock_ollama_resp = MagicMock()
    mock_ollama_resp.message.content = "Hi!"

    with patch(
        "backend.app.api.chat.retrieve_relevant_memories",
        new_callable=AsyncMock,
        return_value=[],
    ), patch(
        "backend.app.api.chat.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_ollama_resp,
    ), patch(
        "backend.app.api.chat.run_background_memory_extraction",
        new_callable=AsyncMock,
    ) as mock_bg_extract:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            response = await client.post(
                "/chat",
                json={
                    "conversation_id": str(conv_id),
                    "message": "Hi there!",  # < 15 chars
                },
                headers=AUTH_HEADERS,
            )

        assert response.status_code == 200
        # Should not be scheduled because len("Hi there!") == 9 < 15
        mock_bg_extract.assert_not_called()

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_run_background_memory_extraction_swallows_errors():
    with patch(
        "backend.app.api.chat.extract_memories",
        side_effect=RuntimeError("Extraction crashed"),
    ):
        # Should complete without raising any exception
        await run_background_memory_extraction(
            user_message="I live in Delhi and I work as a data analyst",
            conversation_id=uuid.uuid4(),
        )
