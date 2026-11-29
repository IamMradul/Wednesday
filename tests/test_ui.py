import os
import re
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from backend.app.core.database import get_db
from backend.app.main import FRONTEND_DIR, UI_CSP, app
from backend.app.models import Conversation

TEST_UI_TOKEN = "ui_test_secret_token_987654"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_UI_TOKEN}"}


@pytest.fixture(autouse=True)
def ui_test_env(monkeypatch):
    monkeypatch.setenv("API_TOKEN", TEST_UI_TOKEN)
    monkeypatch.setenv("ALLOWED_HOSTS", "127.0.0.1,localhost")


def test_root_redirects_to_ui_and_ui_returns_html_with_security_headers():
    # Configure testserver explicitly when using Starlette/FastAPI TestClient
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ALLOWED_HOSTS", "127.0.0.1,localhost,testserver")
        client = TestClient(app, follow_redirects=False)

        root_res = client.get("/")
        assert root_res.status_code in (302, 307)
        assert root_res.headers["location"] == "/ui/"
        assert root_res.headers["x-content-type-options"] == "nosniff"
        assert root_res.headers["referrer-policy"] == "no-referrer"
        assert root_res.headers["x-frame-options"] == "DENY"

        ui_res = client.get("/ui/")
        assert ui_res.status_code == 200
        assert "text/html" in ui_res.headers["content-type"]
        assert ui_res.headers["content-security-policy"] == UI_CSP
        assert ui_res.headers["x-content-type-options"] == "nosniff"
        assert ui_res.headers["referrer-policy"] == "no-referrer"
        assert ui_res.headers["x-frame-options"] == "DENY"

        # API response gets Cache-Control: no-store
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.headers["cache-control"] == "no-store"
        assert health_res.headers["x-content-type-options"] == "nosniff"


@pytest.mark.asyncio
async def test_all_frontend_files_and_index_assets_served_with_correct_types():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # 1. Walk frontend/ dynamically (no hard-coded file list)
        all_files = [p for p in FRONTEND_DIR.rglob("*") if p.is_file()]
        assert len(all_files) >= 8

        for file_path in all_files:
            rel = file_path.relative_to(FRONTEND_DIR).as_posix()
            res = await client.get(f"/ui/{rel}")
            assert res.status_code == 200, f"Expected 200 for /ui/{rel}, got {res.status_code}: {res.text}"
            assert res.headers.get("content-security-policy") == UI_CSP
            assert res.headers.get("x-content-type-options") == "nosniff"

            ctype = res.headers.get("content-type", "")
            if file_path.suffix == ".js":
                assert ctype.startswith("text/javascript"), f"Expected text/javascript for {rel}, got {ctype}"
            elif file_path.suffix == ".css":
                assert ctype.startswith("text/css"), f"Expected text/css for {rel}, got {ctype}"
            elif file_path.suffix == ".html":
                assert ctype.startswith("text/html"), f"Expected text/html for {rel}, got {ctype}"
            elif file_path.suffix in (".jpg", ".jpeg"):
                assert ctype.startswith("image/jpeg"), f"Expected image/jpeg for {rel}, got {ctype}"
            elif file_path.suffix == ".png":
                assert ctype.startswith("image/png"), f"Expected image/png for {rel}, got {ctype}"

        # 2. Verify every <script src>, <link href>, and <img src> in index.html resolves (and favicon uses data: URI)
        index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        script_srcs = re.findall(r'<script[^>]+src=["\']([^"\']+)["\']', index_html, re.IGNORECASE)
        link_hrefs = re.findall(r'<link[^>]+href=["\']([^"\']+)["\']', index_html, re.IGNORECASE)
        img_srcs = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', index_html, re.IGNORECASE)

        assert len(script_srcs) >= 1
        assert len(img_srcs) >= 1
        assert any(href.startswith("data:") for href in link_hrefs), "Missing data: URI favicon in index.html"

        for asset_url in script_srcs + link_hrefs + img_srcs:
            if asset_url.startswith("data:"):
                continue
            assert asset_url.startswith("/ui/"), f"Asset URL must stay under /ui/: {asset_url}"
            asset_res = await client.get(asset_url)
            assert asset_res.status_code == 200, f"Referenced asset {asset_url} returned {asset_res.status_code}"

        # Confirm zero native submit buttons and presence of module-load error fallback banner
        assert not re.search(r'<button[^>]+type=["\']submit["\']', index_html, re.IGNORECASE)
        assert 'id="module-load-error"' in index_html


async def _send_raw_asgi_get(raw_path_str: str):
    """Send an unnormalized raw ASGI GET (--path-as-is semantics) bypassing httpx URL normalization."""
    raw_bytes = raw_path_str.encode("latin-1")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": raw_path_str.split("%")[0] if "%" not in raw_path_str else raw_path_str,
        "raw_path": raw_bytes,
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8000")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    status_code = None
    body_chunks = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            body_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(body_chunks).decode("utf-8", errors="replace")


@pytest.mark.parametrize(
    "raw_attack_path",
    [
        "/ui/js/../../.env",
        "/ui/js/../styles.css/../../.env",
        "/ui/.env",
        "/ui/js/.hidden.js",
        "/ui/.hidden_dir/app.js",
        "/ui/js/%2e%2e/%2e%2e/.env",
        "/ui/..%5c.env",
        "/ui/js\\api.js",
        "/ui/js/api.js\x00.txt",
        "/ui/C:/Windows/win.ini",
    ],
)
@pytest.mark.asyncio
async def test_ui_raw_path_as_is_traversal_and_dotfiles_blocked(raw_attack_path):
    status, body = await _send_raw_asgi_get(raw_attack_path)
    assert status in (400, 404), f"Raw path {raw_attack_path!r} unexpectedly returned {status}"
    assert "DB_PASSWORD" not in body
    assert "FastAPI" not in body


@pytest.mark.asyncio
async def test_ui_blocks_reparse_point_and_symlink_escapes(tmp_path):
    # 1. Reparse point / junction check on a subpath under /ui/js
    fake_stat = MagicMock()
    fake_stat.st_file_attributes = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    real_lstat = os.lstat

    def mock_lstat(p):
        if Path(p).name == "api.js":
            return fake_stat
        return real_lstat(p)

    transport = ASGITransport(app=app)
    with patch("backend.app.main.os.lstat", side_effect=mock_lstat):
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            res = await client.get("/ui/js/api.js")
        assert res.status_code == 404

    # 2. Real os.symlink inside a temporary SafeStaticFiles mount pointing outside
    from backend.app.main import SafeStaticFiles

    mount_root = tmp_path / "ui_root"
    mount_root.mkdir()
    outside = tmp_path / "secret_outside.txt"
    outside.write_text("outside secret", encoding="utf-8")
    escape_link = mount_root / "escape.txt"
    try:
        os.symlink(outside, escape_link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Platform forbids unprivileged symlink creation: {exc}")

    static_mount = SafeStaticFiles(directory=str(mount_root), html=True)
    with pytest.raises(Exception) as exc_info:
        await static_mount.get_response(
            "escape.txt",
            {"type": "http", "path": "/ui/escape.txt", "raw_path": b"/ui/escape.txt"},
        )
    assert getattr(exc_info.value, "status_code", None) == 404


@pytest.mark.parametrize(
    "bad_ui_path",
    [
        "/ui/.env",
        "/ui/%2eenv",
        "/ui/..%2f.env",
        "/ui/../.env",
        "/ui/%2e%2e/.env",
        "/ui/..%5c.env",
        "/ui/..\\backend\\app\\main.py",
        "/ui/../backend/app/main.py",
        "/ui/%2e%2e/%2e%2e/requirements.txt",
        "/ui/js/../../.env",
        "/ui/.git/config",
        "/ui/.htaccess",
    ],
)
@pytest.mark.asyncio
async def test_ui_path_traversal_and_dotfiles_blocked(bad_ui_path):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res = await client.get(bad_ui_path)
    assert res.status_code in (400, 404)
    assert "DB_PASSWORD" not in res.text
    assert "FastAPI" not in res.text


@pytest.mark.asyncio
async def test_trusted_host_protection_rejects_evil_host_and_allows_local():
    transport = ASGITransport(app=app)

    # 127.0.0.1 allowed
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        res_ip = await client.get("/ui/")
        assert res_ip.status_code == 200

    # localhost allowed
    async with AsyncClient(transport=transport, base_url="http://localhost") as client:
        res_local = await client.get("/ui/")
        assert res_local.status_code == 200

    # evil.example rejected
    async with AsyncClient(transport=transport, base_url="http://evil.example") as client:
        res_evil = await client.get("/ui/")
        assert res_evil.status_code == 400

    # testserver rejected under default ALLOWED_HOSTS
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        res_ts = await client.get("/ui/")
        assert res_ts.status_code == 400


def test_frontend_files_contain_no_token_and_no_localstorage():
    assert FRONTEND_DIR.exists()
    text_exts = {".html", ".css", ".js"}
    files = [p for p in FRONTEND_DIR.rglob("*") if p.is_file() and p.suffix in text_exts]
    assert len(files) >= 8

    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        assert TEST_UI_TOKEN not in content, f"Configured test token leaked into {file_path}"
        assert "localStorage" not in content, f"Forbidden 'localStorage' literal found in {file_path}"


def test_frontend_dom_sink_and_csp_lint():
    forbidden_patterns = [
        ("innerHTML", re.compile(r"innerHTML")),
        ("outerHTML", re.compile(r"outerHTML")),
        ("insertAdjacentHTML", re.compile(r"insertAdjacentHTML")),
        ("document.write", re.compile(r"document\.write")),
        ("eval(", re.compile(r"\beval\s*\(")),
        ("new Function", re.compile(r"new\s+Function")),
        ("javascript:", re.compile(r"javascript:", re.IGNORECASE)),
        ("inline on*= handler", re.compile(r"""<\w+[^>]*\son[a-z]+\s*=""", re.IGNORECASE)),
    ]

    text_exts = {".html", ".css", ".js"}
    for file_path in FRONTEND_DIR.rglob("*"):
        if not file_path.is_file() or file_path.suffix not in text_exts:
            continue
        text = file_path.read_text(encoding="utf-8")
        for label, pattern in forbidden_patterns:
            assert not pattern.search(text), f"Forbidden DOM sink ({label}) found in {file_path}"

    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    # Fail if index.html has any <style> block or style= attribute
    assert not re.search(r"<style\b", index_html, re.IGNORECASE), "Inline <style> block not allowed in index.html"
    assert not re.search(r"""\sstyle\s*=""", index_html, re.IGNORECASE), "Inline style= attribute not allowed in index.html"

    # Every <script> tag must have a src attribute and empty body
    script_tags = re.findall(r"<script([^>]*)>(.*?)</script>", index_html, re.IGNORECASE | re.DOTALL)
    assert len(script_tags) >= 1
    for attrs, body in script_tags:
        assert "src=" in attrs.lower(), "Inline <script> without src= not allowed in index.html"
        assert body.strip() == "", "Inline <script> body must be empty in index.html"


@pytest.mark.asyncio
async def test_delete_conversation_endpoint_auth_and_lifecycle():
    conv_id = uuid.uuid4()
    conv = Conversation(
        id=conv_id,
        title="To delete",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    found_res = MagicMock()
    found_res.scalar_one_or_none.return_value = conv
    missing_res = MagicMock()
    missing_res.scalar_one_or_none.return_value = None

    mock_db = MagicMock()
    mock_db.execute = AsyncMock(side_effect=[found_res, missing_res])
    mock_db.delete = AsyncMock()
    mock_db.commit = AsyncMock()

    async def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # Unauthenticated must return 401
        unauth = await client.delete(f"/conversations/{conv_id}")
        assert unauth.status_code == 401

        # Existing conversation deleted -> 204
        res_del = await client.delete(f"/conversations/{conv_id}", headers=AUTH_HEADERS)
        assert res_del.status_code == 204
        mock_db.delete.assert_awaited_once_with(conv)

        # Missing conversation -> 404
        res_404 = await client.delete(f"/conversations/{uuid.uuid4()}", headers=AUTH_HEADERS)
        assert res_404.status_code == 404
