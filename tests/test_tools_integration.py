import uuid
from datetime import datetime, timezone
import pytest
from sqlalchemy import delete, select, text

from backend.app.core.database import AsyncSessionLocal
from backend.app.core.tools.demo_tools import register_demo_tools
from backend.app.core.tools.executor import approve_and_execute, execute_tool
from backend.app.models.audit_log import AuditLog
from backend.app.models.tool_approval import ToolApproval


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_approval_lifecycle_real_db(tmp_path, monkeypatch):
    """
    End-to-end integration test against the real PostgreSQL database.
    Tests that:
    1. execute_tool creates a real ToolApproval in 'pending' status and an AuditLog entry.
    2. approve_and_execute updates status to 'executed' and records the execution in AuditLog.
    3. Cleans up all test rows in a finally block without touching existing memories or conversations.
    """
    register_demo_tools()

    # Direct notes sandbox to temporary folder
    temp_sandbox = tmp_path / "integration_notes"
    temp_sandbox.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NOTES_SANDBOX_DIR", str(temp_sandbox))

    # Check whether the migration has been applied by inspecting table existence
    async with AsyncSessionLocal() as session:
        check_res = await session.execute(
            text("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'tool_approvals');")
        )
        table_exists = check_res.scalar()
        if not table_exists:
            pytest.skip("Database table 'tool_approvals' does not exist yet. Apply the Alembic migration first.")

    unique_suffix = uuid.uuid4().hex[:8]
    note_filename = f"integration_{unique_suffix}.txt"
    created_approval_ids = []

    try:
        # Step 1: execute create_note (medium risk => pending approval)
        async with AsyncSessionLocal() as session:
            res = await execute_tool(
                tool_name="create_note",
                args={"filename": note_filename, "content": f"Integration test payload {unique_suffix}"},
                origin="user",
                conversation_id=None,
                db=session,
            )
            assert res["status"] == "pending_approval"
            approval_id = uuid.UUID(res["approval_id"])
            created_approval_ids.append(approval_id)

        # Step 2: verify state in real database
        async with AsyncSessionLocal() as session:
            db_approval = await session.get(ToolApproval, approval_id)
            assert db_approval is not None
            assert db_approval.status == "pending"
            assert db_approval.tool_name == "create_note"

            audit_res = await session.execute(
                select(AuditLog).where(AuditLog.approval_id == approval_id)
            )
            audit_entries = audit_res.scalars().all()
            assert len(audit_entries) >= 1
            assert audit_entries[0].decision == "REQUIRE_APPROVAL"

        # Step 3: approve and execute
        async with AsyncSessionLocal() as session:
            exec_res = await approve_and_execute(approval_id=approval_id, db=session)
            assert exec_res["status"] == "executed"
            assert (temp_sandbox / note_filename).exists()

        # Step 4: verify execution in real database
        async with AsyncSessionLocal() as session:
            updated_approval = await session.get(ToolApproval, approval_id)
            assert updated_approval.status == "executed"
            assert updated_approval.decided_at is not None

            audit_res = await session.execute(
                select(AuditLog).where(AuditLog.approval_id == approval_id)
            )
            audit_entries = audit_res.scalars().all()
            decisions = [a.decision for a in audit_entries]
            assert "APPROVED_AND_EXECUTED" in decisions

    finally:
        # Strict cleanup of all test artifacts
        if created_approval_ids:
            async with AsyncSessionLocal() as session:
                for app_id in created_approval_ids:
                    await session.execute(delete(AuditLog).where(AuditLog.approval_id == app_id))
                    await session.execute(delete(ToolApproval).where(ToolApproval.id == app_id))
                await session.commit()

