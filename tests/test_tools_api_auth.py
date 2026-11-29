import os
from unittest.mock import AsyncMock, MagicMock
from httpx import ASGITransport, AsyncClient
import pytest

from backend.app.core.database import get_db
from backend.app.main import app

TEST_VALID_TOKEN = "super_secret_test_token_12345"


@pytest.fixture
def auth_env(monkeypatch):
    monkeypatch.setenv("API_TOKEN", TEST_VALID_TOKEN)


@pytest.mark.asyncio
async def test_auth_missing_header_returns_401(auth_env):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res = await client.get("/tools")
        assert res.status_code == 401
        assert "Missing Authorization header" in res.json()["detail"]


@pytest.mark.asyncio
async def test_auth_wrong_token_returns_401(auth_env):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res = await client.get("/tools", headers={"Authorization": "Bearer wrong_token"})
        assert res.status_code == 401
        assert "Invalid API token" in res.json()["detail"]


@pytest.mark.asyncio
async def test_auth_malformed_header_returns_401(auth_env):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res = await client.get("/tools", headers={"Authorization": "Basic 12345"})
        assert res.status_code == 401
        assert "Invalid Authorization header format" in res.json()["detail"]


@pytest.mark.asyncio
async def test_auth_unset_token_fails_closed(monkeypatch):
    monkeypatch.delenv("API_TOKEN", raising=False)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res = await client.get("/tools", headers={"Authorization": "Bearer any_token"})
        assert res.status_code == 500
        assert "API_TOKEN is not configured" in res.json()["detail"]


@pytest.mark.asyncio
async def test_auth_valid_token_accesses_tools(auth_env):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res = await client.get(
            "/tools",
            headers={"Authorization": f"Bearer {TEST_VALID_TOKEN}"},
        )
        assert res.status_code == 200
        data = res.json()
        tool_names = [t["name"] for t in data]
        assert "get_current_time" in tool_names
        assert "create_note" in tool_names
        assert "delete_note" in tool_names


@pytest.mark.asyncio
async def test_all_protected_routes_require_token_and_health_stays_open(auth_env):
    import uuid

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # /health must remain open with no Authorization header
        health_res = await client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "online"

        # /chat, /memories, /conversations, /tools must return 401 without token
        endpoints = [
            ("POST", "/chat", {"message": "hello"}),
            ("GET", "/memories", None),
            ("POST", "/memories/search", {"query": "test"}),
            ("GET", "/conversations", None),
            ("GET", f"/conversations/{uuid.uuid4()}", None),
            ("GET", "/approvals", None),
        ]
        for method, path, payload in endpoints:
            res = await client.request(method, path, json=payload)
            assert res.status_code == 401, f"Expected 401 on {method} {path}, got {res.status_code}"

