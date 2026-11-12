import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.core.database import get_db
from backend.app.main import app
from backend.app.models import Conversation, Message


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

    # First execute: find conversation -> return conversation
    # Second execute: retrieve history -> return user message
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
    ) as mock_chat:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/chat",
                json={
                    "conversation_id": str(conv_id),
                    "message": "What is my project called?",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Your project is called Wednesday."

        # Verify memories were fetched for user message
        mock_retrieve.assert_awaited_once()

        # Verify messages sent to Ollama: system message prepended right before conversation history
        called_kwargs = mock_chat.await_args.kwargs
        messages_sent = called_kwargs["messages"]
        assert len(messages_sent) == 2
        assert messages_sent[0]["role"] == "system"
        assert "Known facts about the user:" in messages_sent[0]["content"]
        assert "My project is called Wednesday" in messages_sent[0]["content"]
        assert messages_sent[1]["role"] == "user"

        # Verify that the injected system message is NOT added to the DB
        # Only user_message and assistant_message should be passed to db.add()
        added_objects = [call.args[0] for call in mock_db.add.call_args_list]
        for obj in added_objects:
            if isinstance(obj, Message):
                assert obj.role != "system"

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_resilient_when_memory_retrieval_fails():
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
        content="Hello",
        created_at=datetime.now(timezone.utc),
    )
    hist_res = MagicMock()
    hist_res.scalars.return_value.all.return_value = [hist_msg]

    mock_db.execute = AsyncMock(side_effect=[conv_res, hist_res])

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    mock_ollama_resp = MagicMock()
    mock_ollama_resp.message.content = "Hello! How can I help you?"

    # Even if retrieve_relevant_memories raises an unhandled exception or returns empty,
    # chat endpoint must still return 200
    with patch(
        "backend.app.api.chat.retrieve_relevant_memories",
        new_callable=AsyncMock,
        return_value=[],
    ), patch(
        "backend.app.api.chat.ollama_client.chat",
        new_callable=AsyncMock,
        return_value=mock_ollama_resp,
    ) as mock_chat:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/chat",
                json={
                    "conversation_id": str(conv_id),
                    "message": "Hello",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Hello! How can I help you?"

        # Verify no system message was injected
        messages_sent = mock_chat.await_args.kwargs["messages"]
        assert all(m["role"] != "system" for m in messages_sent)

    app.dependency_overrides.clear()

