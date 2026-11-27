import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from backend.app.core.tools.demo_tools import register_demo_tools
from backend.app.core.tools.executor import (
    approve_and_execute,
    cancel_approval,
    compute_args_hash,
    deny_approval,
    execute_tool,
    expire_stale_approvals,
)
from backend.app.core.tools.registry import registry
from backend.app.models.audit_log import AuditLog
from backend.app.models.tool_approval import ToolApproval


@pytest.fixture(autouse=True)
def setup_tools():
    register_demo_tools()


@pytest.mark.asyncio
async def test_execute_low_tier_auto_allowed():
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    res = await execute_tool(
        tool_name="get_current_time",
        args={},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    assert res["status"] == "executed"
    assert "utc" in res["result"]
    mock_db.commit.assert_awaited()


@pytest.mark.asyncio
async def test_execute_medium_tier_requires_approval():
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    res = await execute_tool(
        tool_name="create_note",
        args={"filename": "plan.txt", "content": "Phase 3a plan"},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    assert res["status"] == "pending_approval"
    assert res["tool_name"] == "create_note"
    assert "approval_id" in res


@pytest.mark.asyncio
async def test_execute_high_tier_requires_approval():
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    res = await execute_tool(
        tool_name="delete_note",
        args={"filename": "plan.txt"},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    assert res["status"] == "pending_approval"
    assert res["risk_tier"] == "high"


@pytest.mark.asyncio
async def test_execute_unknown_tool_denied():
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    res = await execute_tool(
        tool_name="nonexistent_tool",
        args={},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    assert res["status"] == "denied"
    assert "Unknown tool" in res["reason"]


@pytest.mark.asyncio
async def test_execute_invalid_args_denied():
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    # create_note requires filename and content
    res = await execute_tool(
        tool_name="create_note",
        args={"bad_key": 123},
        origin="user",
        conversation_id=None,
        db=mock_db,
    )
    assert res["status"] == "denied"
    assert "validation failed" in res["reason"].lower()


@pytest.mark.asyncio
async def test_approve_lifecycle_executes_once():
    app_id = uuid.uuid4()
    args_dict = {"filename": "test.txt", "content": "approval content"}
    args_hash = compute_args_hash(args_dict)

    now = datetime.now(timezone.utc)
    approval = ToolApproval(
        id=app_id,
        tool_name="create_note",
        args=args_dict,
        args_hash=args_hash,
        origin="user",
        status="pending",
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = approval
    mock_db.execute = AsyncMock(return_value=mock_res)

    tool = registry.get("create_note")
    with patch.object(tool, "handler", new_callable=AsyncMock) as mock_handle:
        mock_handle.return_value = {"status": "created", "filename": "test.txt"}

        exec_res = await approve_and_execute(app_id, db=mock_db)
        assert exec_res["status"] == "executed"
        assert approval.status == "executed"
        assert approval.decided_at is not None
        mock_handle.assert_awaited_once()

    # Second approve attempt must fail
    mock_res.scalar_one_or_none.return_value = approval
    with pytest.raises(ValueError) as exc:
        await approve_and_execute(app_id, db=mock_db)
    assert "cannot be executed" in str(exc.value)


@pytest.mark.asyncio
async def test_approve_tampered_hash_fails():
    app_id = uuid.uuid4()
    args_dict = {"filename": "test.txt", "content": "real content"}
    # Fake wrong hash
    wrong_hash = "0000000000000000000000000000000000000000000000000000000000000000"

    now = datetime.now(timezone.utc)
    approval = ToolApproval(
        id=app_id,
        tool_name="create_note",
        args=args_dict,
        args_hash=wrong_hash,
        origin="user",
        status="pending",
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = approval
    mock_db.execute = AsyncMock(return_value=mock_res)

    with pytest.raises(ValueError) as exc:
        await approve_and_execute(app_id, db=mock_db)
    assert "hash mismatch" in str(exc.value)
    assert approval.status == "denied"

    audit_calls = [call.args[0] for call in mock_db.add.call_args_list if isinstance(call.args[0], AuditLog)]
    assert len(audit_calls) >= 1
    assert audit_calls[-1].decision == "TAMPERED_DENIED"
    assert audit_calls[-1].risk_tier == "medium"


@pytest.mark.asyncio
async def test_approve_expired_fails():
    app_id = uuid.uuid4()
    args_dict = {"filename": "test.txt", "content": "content"}
    args_hash = compute_args_hash(args_dict)

    past = datetime.now(timezone.utc) - timedelta(minutes=1)
    approval = ToolApproval(
        id=app_id,
        tool_name="create_note",
        args=args_dict,
        args_hash=args_hash,
        origin="user",
        status="pending",
        created_at=past - timedelta(minutes=10),
        expires_at=past,
    )

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = approval
    mock_db.execute = AsyncMock(return_value=mock_res)

    with pytest.raises(ValueError) as exc:
        await approve_and_execute(app_id, db=mock_db)
    assert "expired" in str(exc.value)
    assert approval.status == "expired"

    audit_calls = [call.args[0] for call in mock_db.add.call_args_list if isinstance(call.args[0], AuditLog)]
    assert len(audit_calls) >= 1
    assert audit_calls[-1].decision == "EXPIRED"
    assert audit_calls[-1].risk_tier == "medium"


@pytest.mark.asyncio
async def test_deny_and_cancel_lifecycle():
    app_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    approval = ToolApproval(
        id=app_id,
        tool_name="delete_note",
        args={"filename": "note.txt"},
        args_hash=compute_args_hash({"filename": "note.txt"}),
        origin="user",
        status="pending",
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = approval
    mock_db.execute = AsyncMock(return_value=mock_res)

    deny_res = await deny_approval(app_id, db=mock_db, reason="Not needed")
    assert deny_res["status"] == "denied"
    assert approval.status == "denied"

    # Verify audit record has actual risk tier 'high' for delete_note
    audit_calls = [call.args[0] for call in mock_db.add.call_args_list if isinstance(call.args[0], AuditLog)]
    assert len(audit_calls) >= 1
    assert audit_calls[-1].decision == "USER_DENIED"
    assert audit_calls[-1].risk_tier == "high"

    # Cannot approve after denial
    with pytest.raises(ValueError):
        await approve_and_execute(app_id, db=mock_db)

    # Cancel a fresh pending approval
    approval.status = "pending"
    mock_db.add.reset_mock()
    cancel_res = await cancel_approval(app_id, db=mock_db, reason="User cancelled")
    assert cancel_res["status"] == "cancelled"
    assert approval.status == "cancelled"

    audit_calls2 = [call.args[0] for call in mock_db.add.call_args_list if isinstance(call.args[0], AuditLog)]
    assert len(audit_calls2) >= 1
    assert audit_calls2[-1].decision == "USER_CANCELLED"
    assert audit_calls2[-1].risk_tier == "high"

    # Cannot approve after cancellation
    with pytest.raises(ValueError):
        await approve_and_execute(app_id, db=mock_db)


@pytest.mark.asyncio
async def test_expire_stale_approvals_mock_idempotent():
    app_id = uuid.uuid4()
    past = datetime.now(timezone.utc) - timedelta(minutes=5)
    approval = ToolApproval(
        id=app_id,
        tool_name="create_note",
        args={"filename": "mock.txt", "content": "hi"},
        args_hash=compute_args_hash({"filename": "mock.txt", "content": "hi"}),
        origin="user",
        status="pending",
        created_at=past - timedelta(minutes=10),
        expires_at=past,
    )

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = [approval]
    mock_db.execute = AsyncMock(return_value=mock_res)

    # First run expires the approval
    count1 = await expire_stale_approvals(mock_db)
    assert count1 == 1
    assert approval.status == "expired"
    assert approval.decided_at is not None

    audit_calls = [call.args[0] for call in mock_db.add.call_args_list if isinstance(call.args[0], AuditLog)]
    assert len(audit_calls) == 1
    assert audit_calls[0].decision == "EXPIRED"
    assert audit_calls[0].risk_tier == "medium"
    assert audit_calls[0].approval_id == app_id

    # Second run is idempotent (approval.status is already "expired")
    count2 = await expire_stale_approvals(mock_db)
    assert count2 == 0
    audit_calls_after = [call.args[0] for call in mock_db.add.call_args_list if isinstance(call.args[0], AuditLog)]
    assert len(audit_calls_after) == 1


@pytest.mark.asyncio
async def test_deny_and_cancel_expired_fail_with_clear_message():
    app_id = uuid.uuid4()
    past = datetime.now(timezone.utc) - timedelta(minutes=5)
    approval = ToolApproval(
        id=app_id,
        tool_name="create_note",
        args={"filename": "mock.txt", "content": "hi"},
        args_hash=compute_args_hash({"filename": "mock.txt", "content": "hi"}),
        origin="user",
        status="expired",
        created_at=past - timedelta(minutes=10),
        expires_at=past,
    )

    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = approval
    mock_res.scalars.return_value.all.return_value = []
    mock_db.execute = AsyncMock(return_value=mock_res)

    with pytest.raises(ValueError) as exc_deny:
        await deny_approval(app_id, db=mock_db)
    assert "expired and cannot be denied" in str(exc_deny.value).lower()

    with pytest.raises(ValueError) as exc_cancel:
        await cancel_approval(app_id, db=mock_db)
    assert "expired and cannot be cancelled" in str(exc_cancel.value).lower()
