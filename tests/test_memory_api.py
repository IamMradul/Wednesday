import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.core.database import get_db
from backend.app.main import app
from backend.app.models import Memory


TEST_TOKEN = "test_memory_auth_token_123"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture(autouse=True)
def set_test_token(monkeypatch):
    monkeypatch.setenv("API_TOKEN", TEST_TOKEN)


@pytest.mark.asyncio
async def test_create_memory_success():
    fake_id = uuid.uuid4()
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    fake_vector = [0.1] * 768

    async def fake_refresh(instance):
        instance.id = fake_id
        instance.created_at = datetime.now(timezone.utc)
        instance.updated_at = datetime.now(timezone.utc)

    mock_db.refresh.side_effect = fake_refresh

    with patch(
        "backend.app.api.memories.embed_document",
        new_callable=AsyncMock,
        return_value=fake_vector,
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            response = await client.post(
                "/memories",
                json={
                    "category": "project",
                    "content": "My project is called Wednesday",
                    "importance": 4,
                },
                headers=AUTH_HEADERS,
            )

        assert response.status_code == 201
        data = response.json()
        assert data["category"] == "project"
        assert data["content"] == "My project is called Wednesday"
        assert data["importance"] == 4
        assert data["source"] == "manual"
        assert data["superseded_by"] is None
        assert "embedding" not in data

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_create_memory_validation():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # Empty category
        resp1 = await client.post("/memories", json={"category": "", "content": "valid", "importance": 3}, headers=AUTH_HEADERS)
        assert resp1.status_code in (400, 422)

        # Empty content
        resp2 = await client.post("/memories", json={"category": "cat", "content": "", "importance": 3}, headers=AUTH_HEADERS)
        assert resp2.status_code in (400, 422)

        # Importance out of range
        resp3 = await client.post("/memories", json={"category": "cat", "content": "valid", "importance": 10}, headers=AUTH_HEADERS)
        assert resp3.status_code == 422


@pytest.mark.asyncio
async def test_get_memory_404():
    mock_db = MagicMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_result)

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.get(f"/memories/{uuid.uuid4()}", headers=AUTH_HEADERS)
        assert response.status_code == 404

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_memories_hides_superseded_by_default():
    mock_db = MagicMock()
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = []
    mock_db.execute = AsyncMock(return_value=mock_result)

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.get("/memories", headers=AUTH_HEADERS)
        assert response.status_code == 200

        called_stmt = mock_db.execute.call_args[0][0]
        compiled_sql = str(called_stmt)
        assert "memories.superseded_by IS NULL" in compiled_sql

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_memories_includes_superseded_when_requested():
    mock_db = MagicMock()
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = []
    mock_db.execute = AsyncMock(return_value=mock_result)

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.get("/memories?include_superseded=true", headers=AUTH_HEADERS)
        assert response.status_code == 200

        called_stmt = mock_db.execute.call_args[0][0]
        compiled_sql = str(called_stmt)
        assert "memories.superseded_by IS NULL" not in compiled_sql

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_delete_memory():
    mem_id = uuid.uuid4()
    mock_db = MagicMock()
    mock_db.delete = AsyncMock()
    mock_db.commit = AsyncMock()
    mock_mem = Memory(
        id=mem_id,
        category="pref",
        content="Likes dark mode",
        importance=3,
        source="manual",
        superseded_by=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_mem
    mock_db.execute = AsyncMock(return_value=mock_result)

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.delete(f"/memories/{mem_id}", headers=AUTH_HEADERS)
        assert response.status_code == 204
        mock_db.delete.assert_awaited_once_with(mock_mem)

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_search_memories():
    mem_id = uuid.uuid4()
    mock_db = MagicMock()
    mock_mem = Memory(
        id=mem_id,
        category="project",
        content="My project is called Wednesday",
        importance=4,
        source="user_stated",
        source_conversation_id=None,
        superseded_by=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    mock_result = MagicMock()
    mock_result.all.return_value = [(mock_mem, 0.9123)]
    mock_db.execute = AsyncMock(return_value=mock_result)

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    with patch(
        "backend.app.api.memories.embed_query",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            response = await client.post(
                "/memories/search",
                json={"query": "What is my project?", "limit": 3},
                headers=AUTH_HEADERS,
            )

        assert response.status_code == 200
        results = response.json()
        assert len(results) == 1
        assert results[0]["id"] == str(mem_id)
        assert results[0]["content"] == "My project is called Wednesday"
        assert results[0]["source"] == "user_stated"
        assert results[0]["superseded_by"] is None
        assert abs(results[0]["similarity"] - 0.9123) < 1e-4

        # Verify SQL statement checks superseded_by IS NULL
        called_stmt = mock_db.execute.call_args[0][0]
        compiled_sql = str(called_stmt)
        assert "memories.superseded_by IS NULL" in compiled_sql

    app.dependency_overrides.clear()
