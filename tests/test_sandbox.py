import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import pytest

from backend.app.core.tools.demo_tools import (
    CreateNoteArgs,
    DeleteNoteArgs,
    get_sandbox_dir,
    handle_create_note,
    handle_delete_note,
    handle_list_notes,
    ListNotesArgs,
    register_demo_tools,
    validate_safe_filename,
    validate_sandbox_path,
)
from backend.app.core.tools.executor import execute_tool
from backend.app.models.audit_log import AuditLog
from backend.app.models.tool_approval import ToolApproval

ATTACK_NAMES = [
    "../../evil.txt",
    "..\\evil.txt",
    "../../etc/passwd",
    "/etc/passwd",
    "C:\\Windows\\System32\\cmd.exe",
    "C:file.txt",
    "note.txt:stream",
    "nested/folder/note.txt",
    "nested\\folder\\note.txt",
    "a/b.txt",
    "..",
    ".",
    ".hidden",
    "trailing_dot.",
    "CON",
    "con.txt",
    "nul.txt",
    "aux",
    "com1",
    "",
    "   ",
    "a" * 300,
    "demo.txt ",
    " demo.txt",
    "evil\x00filename.txt",
    "name; rm -rf /",
]


@pytest.fixture(autouse=True)
def sandbox_env(tmp_path, monkeypatch):
    """Use a clean temporary directory as the notes sandbox for all tests."""
    temp_sandbox = tmp_path / "notes"
    temp_sandbox.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NOTES_SANDBOX_DIR", str(temp_sandbox))
    register_demo_tools()
    return temp_sandbox


def test_sandbox_path_validation_valid(sandbox_env):
    path = validate_sandbox_path("my_note.txt")
    assert path == sandbox_env / "my_note.txt"

    path2 = validate_sandbox_path("valid-note_2026.md")
    assert path2 == sandbox_env / "valid-note_2026.md"


@pytest.mark.parametrize("bad_name", ATTACK_NAMES)
def test_sandbox_filename_validation_rejected_at_schema(sandbox_env, bad_name):
    """Verify that bad filenames are rejected in validate_safe_filename / Pydantic schema."""
    with pytest.raises(ValueError):
        validate_safe_filename(bad_name)

    with pytest.raises(Exception):
        CreateNoteArgs(filename=bad_name, content="Sample content")

    with pytest.raises(Exception):
        DeleteNoteArgs(filename=bad_name)


@pytest.mark.parametrize("bad_name", ATTACK_NAMES)
@pytest.mark.asyncio
async def test_execute_create_note_attack_denied_no_approval_row(sandbox_env, bad_name):
    """
    CRITICAL: Attack filenames must be rejected during argument validation BEFORE permissions.decide().
    They must return status 'denied' (NEVER 'pending_approval'), create NO approval row,
    and write an audit record with decision 'DENY'.
    """
    mock_db = MagicMock()
    mock_db.commit = AsyncMock()

    res = await execute_tool(
        tool_name="create_note",
        args={"filename": bad_name, "content": "evil payload"},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )

    assert res["status"] == "denied"
    assert "validation failed" in res["reason"].lower()

    # Ensure NO ToolApproval object was added to the database
    added_objs = [call.args[0] for call in mock_db.add.call_args_list]
    approvals = [obj for obj in added_objs if isinstance(obj, ToolApproval)]
    assert len(approvals) == 0, f"Expected NO ToolApproval for attack '{bad_name}', but found {approvals}"

    # Ensure AuditLog record was written with decision DENY and risk_tier medium
    audit_logs = [obj for obj in added_objs if isinstance(obj, AuditLog)]
    assert len(audit_logs) >= 1
    assert audit_logs[0].decision == "DENY"
    assert audit_logs[0].tool_name == "create_note"
    assert audit_logs[0].risk_tier == "medium"


@pytest.mark.parametrize("bad_name", ATTACK_NAMES)
@pytest.mark.asyncio
async def test_execute_delete_note_attack_denied_no_approval_row(sandbox_env, bad_name):
    """Attack filenames on delete_note must be denied immediately with NO approval row."""
    mock_db = MagicMock()
    mock_db.commit = AsyncMock()

    res = await execute_tool(
        tool_name="delete_note",
        args={"filename": bad_name},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )

    assert res["status"] == "denied"
    assert "validation failed" in res["reason"].lower()

    added_objs = [call.args[0] for call in mock_db.add.call_args_list]
    approvals = [obj for obj in added_objs if isinstance(obj, ToolApproval)]
    assert len(approvals) == 0

    audit_logs = [obj for obj in added_objs if isinstance(obj, AuditLog)]
    assert len(audit_logs) >= 1
    assert audit_logs[0].decision == "DENY"
    assert audit_logs[0].tool_name == "delete_note"
    assert audit_logs[0].risk_tier == "high"


@pytest.mark.asyncio
async def test_create_and_delete_note_lifecycle(sandbox_env):
    create_args = CreateNoteArgs(filename="test_note.txt", content="Hello, Wednesday!")
    create_res = await handle_create_note(create_args)
    assert create_res["status"] == "created"
    assert (sandbox_env / "test_note.txt").exists()
    assert (sandbox_env / "test_note.txt").read_text(encoding="utf-8") == "Hello, Wednesday!"

    list_res = await handle_list_notes(ListNotesArgs())
    assert list_res["count"] == 1
    assert list_res["notes"][0]["filename"] == "test_note.txt"

    delete_args = DeleteNoteArgs(filename="test_note.txt")
    del_res = await handle_delete_note(delete_args)
    assert del_res["status"] == "deleted"
    assert not (sandbox_env / "test_note.txt").exists()


@pytest.mark.asyncio
async def test_delete_nonexistent_note_fails(sandbox_env):
    delete_args = DeleteNoteArgs(filename="nonexistent.txt")
    with pytest.raises(FileNotFoundError):
        await handle_delete_note(delete_args)


@pytest.mark.asyncio
async def test_create_note_size_limit(sandbox_env, monkeypatch):
    from backend.app.core.tools import demo_tools
    monkeypatch.setattr(demo_tools, "MAX_NOTE_SIZE_BYTES", 50)

    # 60 bytes > 50 bytes
    create_args = CreateNoteArgs(filename="big_note.txt", content="A" * 60)
    with pytest.raises(ValueError) as exc:
        await handle_create_note(create_args)
    assert "exceeds size limit" in str(exc.value)
