import os
import uuid
from datetime import datetime, timedelta, timezone
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import delete, select, text

from backend.app.core.database import AsyncSessionLocal
from backend.app.core.tools.demo_tools import register_demo_tools
from backend.app.core.tools.executor import (
    approve_and_execute,
    cancel_approval,
    deny_approval,
    expire_stale_approvals,
)
from backend.app.main import app
from backend.app.models.audit_log import AuditLog
from backend.app.models.tool_approval import ToolApproval

TEST_API_TOKEN = "test_expiry_token_abcdef"


@pytest.fixture
def expiry_env(tmp_path, monkeypatch):
    """Set up clean sandbox directory and API token."""
    register_demo_tools()
    temp_sandbox = tmp_path / "expiry_notes"
    temp_sandbox.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NOTES_SANDBOX_DIR", str(temp_sandbox))
    monkeypatch.setenv("API_TOKEN", TEST_API_TOKEN)
    return temp_sandbox


@pytest.mark.asyncio
async def test_stale_approval_lifecycle_and_api(expiry_env, monkeypatch):
    """
    Comprehensive test for stale approval expiration:
    1. A pending approval past expires_at shows as expired in GET /approvals and GET /approvals/{id}.
    2. It is not returned by status=pending; it is returned by status=expired.
    3. approve, deny, and cancel all fail with clear expired messages.
    4. Calling expire_stale_approvals(db) twice writes only one audit record.
    5. Uses monkeypatched frozen time, not sleeps.
    """
    # Ensure tool_approvals table exists in DB
    async with AsyncSessionLocal() as session:
        check_res = await session.execute(
            text("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'tool_approvals');")
        )
        if not check_res.scalar():
            pytest.skip("Table 'tool_approvals' does not exist. Apply migrations first.")

    # Time T0: baseline
    base_time = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    current_time = base_time

    def mock_now():
        return current_time

    monkeypatch.setattr("backend.app.core.tools.executor.get_utc_now", mock_now)

    headers = {"Authorization": f"Bearer {TEST_API_TOKEN}"}
    transport = ASGITransport(app=app)
    created_approval_ids = []

    try:
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            # Step 1: Create a pending approval at T0
            note_name = f"stale_test_{uuid.uuid4().hex[:8]}.txt"
            exec_res = await client.post(
                "/tools/execute",
                json={"tool_name": "create_note", "args": {"filename": note_name, "content": "Stale note content"}},
                headers=headers,
            )
            assert exec_res.status_code == 200
            exec_data = exec_res.json()
            assert exec_data["status"] == "pending_approval"
            approval_id_str = exec_data["approval_id"]
            approval_id = uuid.UUID(approval_id_str)
            created_approval_ids.append(approval_id)

            # At T0, verify it is pending
            detail_res = await client.get(f"/approvals/{approval_id_str}", headers=headers)
            assert detail_res.status_code == 200
            assert detail_res.json()["status"] == "pending"

            pending_list_res = await client.get("/approvals?status=pending", headers=headers)
            assert pending_list_res.status_code == 200
            pending_ids = [item["id"] for item in pending_list_res.json()]
            assert approval_id_str in pending_ids

            # Step 2: Advance time past expiry (10 min expiry + 5 min margin = 15 min later)
            current_time = base_time + timedelta(minutes=15)

            # Step 3: Verify GET /approvals/{id} now returns status="expired"
            detail_past_res = await client.get(f"/approvals/{approval_id_str}", headers=headers)
            assert detail_past_res.status_code == 200
            assert detail_past_res.json()["status"] == "expired"

            # Step 4: Verify GET /approvals list returns it with status="expired"
            full_list_res = await client.get("/approvals", headers=headers)
            assert full_list_res.status_code == 200
            matching_items = [item for item in full_list_res.json() if item["id"] == approval_id_str]
            assert len(matching_items) == 1
            assert matching_items[0]["status"] == "expired"

            # Step 5: Verify it is NOT returned by status=pending
            pending_filter_res = await client.get("/approvals?status=pending", headers=headers)
            assert pending_filter_res.status_code == 200
            pending_ids_after = [item["id"] for item in pending_filter_res.json()]
            assert approval_id_str not in pending_ids_after

            # Verify it IS returned by status=expired
            expired_filter_res = await client.get("/approvals?status=expired", headers=headers)
            assert expired_filter_res.status_code == 200
            expired_ids = [item["id"] for item in expired_filter_res.json()]
            assert approval_id_str in expired_ids

            # Step 6: Verify approve fails with clear error message
            approve_res = await client.post(f"/approvals/{approval_id_str}/approve", headers=headers)
            assert approve_res.status_code == 400
            assert "expired" in approve_res.json()["detail"].lower()

            # Verify deny fails on expired approval
            deny_res = await client.post(f"/approvals/{approval_id_str}/deny", headers=headers)
            assert deny_res.status_code == 400
            assert "expired" in deny_res.json()["detail"].lower()

            # Verify cancel fails on expired approval
            cancel_res = await client.post(f"/approvals/{approval_id_str}/cancel", headers=headers)
            assert cancel_res.status_code == 400
            assert "expired" in cancel_res.json()["detail"].lower()

        # Step 7: Idempotency check on helper
        # Call expire_stale_approvals(session) twice directly
        async with AsyncSessionLocal() as session:
            count1 = await expire_stale_approvals(session)
            count2 = await expire_stale_approvals(session)
            # Already expired above, so count should be 0
            assert count1 == 0
            assert count2 == 0

            # Verify audit records in DB: exactly one EXPIRED audit record exists for this approval
            audit_stmt = select(AuditLog).where(
                AuditLog.approval_id == approval_id,
                AuditLog.decision == "EXPIRED",
            )
            audit_res = await session.execute(audit_stmt)
            expired_logs = audit_res.scalars().all()
            assert len(expired_logs) == 1
            assert expired_logs[0].risk_tier == "medium"  # create_note is medium risk
            assert expired_logs[0].tool_name == "create_note"

    finally:
        # Cleanup created rows from real DB
        if created_approval_ids:
            async with AsyncSessionLocal() as cleanup_session:
                await cleanup_session.execute(
                    delete(AuditLog).where(AuditLog.approval_id.in_(created_approval_ids))
                )
                await cleanup_session.execute(
                    delete(ToolApproval).where(ToolApproval.id.in_(created_approval_ids))
                )
                await cleanup_session.commit()


@pytest.mark.asyncio
async def test_expire_stale_approvals_helper_idempotent_direct(monkeypatch):
    """
    Direct test inserting a pending approval with expires_at in the past,
    calling expire_stale_approvals(db) twice, and asserting only 1 audit record is written.
    """
    async with AsyncSessionLocal() as session:
        check_res = await session.execute(
            text("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'tool_approvals');")
        )
        if not check_res.scalar():
            pytest.skip("Table 'tool_approvals' does not exist. Apply migrations first.")

    now = datetime.now(timezone.utc)
    app_id = uuid.uuid4()
    past_time = now - timedelta(minutes=5)

    created_ids = [app_id]
    try:
        # Insert a pending approval directly with past expires_at
        async with AsyncSessionLocal() as session:
            approval = ToolApproval(
                id=app_id,
                tool_name="delete_note",
                args={"filename": "stale_note.txt"},
                args_hash="fake_hash",
                origin="user",
                status="pending",
                created_at=past_time - timedelta(minutes=10),
                expires_at=past_time,
            )
            session.add(approval)
            await session.commit()

        # Call 1: should expire the approval and write 1 audit entry
        async with AsyncSessionLocal() as session:
            c1 = await expire_stale_approvals(session)
            assert c1 >= 1

        # Call 2: should find 0 pending rows, write 0 audit entries
        async with AsyncSessionLocal() as session:
            c2 = await expire_stale_approvals(session)
            assert c2 == 0

            # Verify status in database
            refreshed = await session.get(ToolApproval, app_id)
            assert refreshed.status == "expired"
            assert refreshed.decided_at is not None

            # Verify audit records: exactly ONE EXPIRED record
            audit_stmt = select(AuditLog).where(
                AuditLog.approval_id == app_id,
                AuditLog.decision == "EXPIRED",
            )
            audit_res = await session.execute(audit_stmt)
            expired_audits = audit_res.scalars().all()
            assert len(expired_audits) == 1
            assert expired_audits[0].risk_tier == "high"  # delete_note is high risk

            # Direct executor calls fail with clear message
            with pytest.raises(ValueError) as exc_app:
                await approve_and_execute(app_id, db=session)
            assert "expired" in str(exc_app.value).lower()

            with pytest.raises(ValueError) as exc_deny:
                await deny_approval(app_id, db=session)
            assert "expired" in str(exc_deny.value).lower()

            with pytest.raises(ValueError) as exc_can:
                await cancel_approval(app_id, db=session)
            assert "expired" in str(exc_can.value).lower()

    finally:
        async with AsyncSessionLocal() as cleanup_session:
            await cleanup_session.execute(
                delete(AuditLog).where(AuditLog.approval_id.in_(created_ids))
            )
            await cleanup_session.execute(
                delete(ToolApproval).where(ToolApproval.id.in_(created_ids))
            )
            await cleanup_session.commit()

