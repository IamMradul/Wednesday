import uuid
from unittest.mock import AsyncMock, MagicMock
import pytest

from backend.app.core.tools.demo_tools import register_demo_tools
from backend.app.core.tools.executor import (
    execute_tool,
    redact_secrets_in_text,
    sanitize_for_audit,
    summarize_for_audit,
    write_audit_entry,
)
from backend.app.models.audit_log import AuditLog


@pytest.fixture(autouse=True)
def setup_tools():
    register_demo_tools()


def test_redact_secrets():
    text_with_api_key = "Using api_key: sk-12345678901234567890abcdef for auth"
    redacted = redact_secrets_in_text(text_with_api_key)
    assert "sk-" not in redacted
    assert "[REDACTED_SECRET]" in redacted

    text_with_gh_token = "Deploy with ghp_1234567890abcdef1234567890abcdef"
    redacted2 = redact_secrets_in_text(text_with_gh_token)
    assert "ghp_" not in redacted2
    assert "[REDACTED_SECRET]" in redacted2


def test_sanitize_large_file_contents():
    data = {
        "filename": "huge.txt",
        "content": "Secret notes " * 100,  # > 50 chars
    }
    sanitized = sanitize_for_audit(data)
    assert sanitized["filename"] == "huge.txt"
    assert "<1300 chars text>" in sanitized["content"]
    assert "Secret notes" not in sanitized["content"]


def test_summarize_caps_length():
    huge_data = {f"key_{i}": f"val_{i}_" + "x" * 30 for i in range(30)}
    summary = summarize_for_audit(huge_data, max_length=500)
    assert len(summary) <= 500
    assert summary.endswith("...")


@pytest.mark.asyncio
async def test_audit_entry_written_on_allow_and_deny():
    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    # ALLOW path
    await execute_tool(
        tool_name="get_current_time",
        args={},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    added_objs = [call.args[0] for call in mock_db.add.call_args_list]
    audit_entries = [obj for obj in added_objs if isinstance(obj, AuditLog)]
    assert len(audit_entries) >= 1
    assert audit_entries[0].decision == "ALLOW"
    assert audit_entries[0].tool_name == "get_current_time"

    # DENY path
    mock_db.add.reset_mock()
    await execute_tool(
        tool_name="unknown_tool",
        args={},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    added_objs2 = [call.args[0] for call in mock_db.add.call_args_list]
    audit_entries2 = [obj for obj in added_objs2 if isinstance(obj, AuditLog)]
    assert len(audit_entries2) >= 1
    assert audit_entries2[0].decision == "DENY"


def test_no_update_or_delete_audit_routes():
    from backend.app.main import app

    # Check all registered routes on the FastAPI app
    methods_and_paths = [
        (route.path, method)
        for route in app.routes
        if hasattr(route, "methods")
        for method in route.methods
    ]

    for path, method in methods_and_paths:
        if "audit-log" in path:
            assert method == "GET", f"Audit log must be read-only! Found {method} {path}"
