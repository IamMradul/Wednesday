import asyncio
import hashlib
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.memory_extractor import SECRET_PATTERNS
from backend.app.core.permissions import decide, normalize_origin
from backend.app.core.tools.registry import Tool, registry
from backend.app.models.audit_log import AuditLog
from backend.app.models.message import Message
from backend.app.models.tool_approval import ToolApproval

logger = logging.getLogger(__name__)

DEFAULT_APPROVAL_EXPIRY_MINUTES = 10
DEFAULT_TOOL_TIMEOUT_SECONDS = 15.0

# Registry for in-flight tasks allowing best-effort cancellation
RUNNING_TASKS: Dict[str, asyncio.Task] = {}


def compute_args_hash(args: Dict[str, Any]) -> str:
    """Return SHA-256 hex digest of canonically serialized arguments."""
    canonical_json = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def get_utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def redact_secrets_in_text(text: str) -> str:
    """Replace any substrings matching secret patterns with [REDACTED_SECRET]."""
    redacted = text
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def sanitize_for_audit(val: Any) -> Any:
    """Recursively redact secrets and replace large file contents in audit summary."""
    if isinstance(val, dict):
        sanitized = {}
        for k, v in val.items():
            if str(k).lower() in ("content", "file_content", "body") and isinstance(v, str) and len(v) > 50:
                sanitized[k] = f"<{len(v)} chars text>"
            else:
                sanitized[k] = sanitize_for_audit(v)
        return sanitized
    elif isinstance(val, list):
        return [sanitize_for_audit(item) for item in val]
    elif isinstance(val, str):
        if len(val) > 200:
            val = val[:100] + "...<truncated>..." + val[-50:]
        return redact_secrets_in_text(val)
    elif isinstance(val, (int, float, bool)) or val is None:
        return val
    else:
        return redact_secrets_in_text(str(val))


def summarize_for_audit(data: Any, max_length: int = 500) -> str:
    """Produce a safe, redacted, length-capped summary string for audit_log."""
    if data is None:
        return ""
    try:
        sanitized = sanitize_for_audit(data)
        serialized = json.dumps(sanitized, separators=(",", ":"), default=str)
    except Exception:
        serialized = redact_secrets_in_text(str(data))

    final_str = redact_secrets_in_text(serialized)
    if len(final_str) > max_length:
        return final_str[:max_length - 3] + "..."
    return final_str


def format_tool_message_content(
    tool_name: str,
    status: str,
    approval_id: Optional[str] = None,
    detail: Any = None,
    max_length: int = 1000,
) -> str:
    """
    Build a compact, secret-redacted tool message string for conversation persistence (role='tool').
    """
    header_parts = [f"tool='{tool_name}'", f"status='{status}'"]
    if approval_id:
        header_parts.append(f"approval_id='{approval_id}'")
    prefix = "TOOL RESULT" if status == "executed" else "TOOL EVENT"
    header = f"{prefix} ({', '.join(header_parts)})"

    if detail is None:
        return header

    try:
        detail_str = (
            json.dumps(sanitize_for_audit(detail), separators=(",", ":"), default=str)
            if isinstance(detail, (dict, list))
            else redact_secrets_in_text(str(detail))
        )
    except Exception:
        detail_str = redact_secrets_in_text(str(detail))

    full = f"{header}: {detail_str}"
    if len(full) > max_length:
        return full[: max_length - 14] + "... [truncated]"
    return full


async def append_tool_message_to_conversation(
    db: AsyncSession,
    conversation_id: Optional[uuid.UUID],
    tool_name: str,
    status: str,
    approval_id: Optional[str] = None,
    detail: Any = None,
) -> Optional[Message]:
    """Append a compact role='tool' message to a conversation when conversation_id is set."""
    if conversation_id is None:
        return None
    msg = Message(
        conversation_id=conversation_id,
        role="tool",
        content=format_tool_message_content(
            tool_name=tool_name,
            status=status,
            approval_id=approval_id,
            detail=detail,
        ),
    )
    db.add(msg)
    await db.commit()
    return msg


async def write_audit_entry(
    db: AsyncSession,
    tool_name: str,
    origin: str,
    risk_tier: str,
    decision: str,
    reason: str,
    args_data: Any,
    result_data: Any = None,
    error: Optional[str] = None,
    approval_id: Optional[uuid.UUID] = None,
    conversation_id: Optional[uuid.UUID] = None,
) -> AuditLog:
    """Append-only audit log entry."""
    entry = AuditLog(
        timestamp=get_utc_now(),
        tool_name=tool_name,
        origin=origin,
        risk_tier=risk_tier,
        decision=decision,
        reason=reason,
        args_summary=summarize_for_audit(args_data),
        result_summary=summarize_for_audit(result_data) if result_data is not None else None,
        error=error[:500] if error else None,
        approval_id=approval_id,
        conversation_id=conversation_id,
    )
    db.add(entry)
    await db.commit()
    return entry


async def execute_tool(
    tool_name: str,
    args: Dict[str, Any],
    origin: str,
    conversation_id: Optional[uuid.UUID],
    db: AsyncSession,
    timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Full pipeline execution manager:
    lookup -> validate -> decide -> (ALLOW: run; REQUIRE_APPROVAL: create pending; DENY: refuse) -> audit log
    """
    clean_origin = normalize_origin(origin)

    # 1. Lookup tool in registry
    tool = registry.get(tool_name)
    if not tool:
        reason = f"Unknown tool '{tool_name}'."
        await write_audit_entry(
            db=db,
            tool_name=tool_name,
            origin=clean_origin,
            risk_tier="unknown",
            decision="DENY",
            reason=reason,
            args_data=args,
            error=reason,
            conversation_id=conversation_id,
        )
        return {"status": "denied", "reason": reason}

    # 2. Validate arguments before permission decision
    try:
        validated_args = tool.args_model(**args)
    except ValidationError as val_err:
        reason = f"Argument validation failed: {str(val_err)}"
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="DENY",
            reason=reason,
            args_data=args,
            error=reason,
            conversation_id=conversation_id,
        )
        return {"status": "denied", "reason": reason}

    validated_dict = validated_args.model_dump()

    # 3. Deterministic permission decision
    decision, reason = decide(
        tool=tool,
        validated_args=validated_args,
        origin=clean_origin,
    )

    # 4. Handle DENY
    if decision == "DENY":
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="DENY",
            reason=reason,
            args_data=validated_dict,
            conversation_id=conversation_id,
        )
        return {"status": "denied", "reason": reason}

    # 5. Handle REQUIRE_APPROVAL
    if decision == "REQUIRE_APPROVAL":
        args_hash = compute_args_hash(validated_dict)
        now = get_utc_now()
        expires_at = now + timedelta(minutes=DEFAULT_APPROVAL_EXPIRY_MINUTES)

        approval = ToolApproval(
            tool_name=tool.name,
            args=validated_dict,
            args_hash=args_hash,
            origin=clean_origin,
            status="pending",
            created_at=now,
            expires_at=expires_at,
            conversation_id=conversation_id,
        )
        db.add(approval)
        await db.commit()
        await db.refresh(approval)

        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="REQUIRE_APPROVAL",
            reason=reason,
            args_data=validated_dict,
            approval_id=approval.id,
            conversation_id=conversation_id,
        )

        return {
            "status": "pending_approval",
            "approval_id": str(approval.id),
            "tool_name": tool.name,
            "risk_tier": tool.risk_tier,
            "expires_at": expires_at.isoformat(),
            "reason": reason,
        }

    # 6. Handle ALLOW -> Execute with timeout
    exec_id = str(uuid.uuid4())
    task = asyncio.create_task(tool.handler(validated_args))
    RUNNING_TASKS[exec_id] = task

    try:
        result = await asyncio.wait_for(task, timeout=timeout)
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="ALLOW",
            reason=reason,
            args_data=validated_dict,
            result_data=result,
            conversation_id=conversation_id,
        )
        return {
            "status": "executed",
            "tool_name": tool.name,
            "result": result,
        }
    except asyncio.TimeoutError:
        err_msg = f"Execution of tool '{tool.name}' timed out after {timeout} seconds."
        logger.warning(err_msg)
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="ALLOW",
            reason=reason,
            args_data=validated_dict,
            error=err_msg,
            conversation_id=conversation_id,
        )
        return {"status": "error", "error": err_msg}
    except asyncio.CancelledError:
        err_msg = f"Execution of tool '{tool.name}' was cancelled."
        logger.info(err_msg)
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="ALLOW",
            reason=reason,
            args_data=validated_dict,
            error=err_msg,
            conversation_id=conversation_id,
        )
        return {"status": "cancelled", "error": err_msg}
    except Exception as exc:
        err_msg = f"Handler failed: {str(exc)}"
        logger.error("Error executing tool '%s': %s", tool.name, exc, exc_info=True)
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=clean_origin,
            risk_tier=tool.risk_tier,
            decision="ALLOW",
            reason=reason,
            args_data=validated_dict,
            error=err_msg,
            conversation_id=conversation_id,
        )
        return {"status": "error", "error": err_msg}
    finally:
        RUNNING_TASKS.pop(exec_id, None)


async def expire_stale_approvals(db: AsyncSession) -> int:
    """
    Expire pending tool approvals whose expires_at is in the past.
    Sets status='expired', decided_at=now, and writes one append-only audit record per approval.
    Idempotent: each approval gets at most one EXPIRED audit record.
    """
    now = get_utc_now()
    stmt = (
        select(ToolApproval)
        .where(
            ToolApproval.status == "pending",
            ToolApproval.expires_at < now,
        )
    )
    res = await db.execute(stmt)
    stale_approvals = res.scalars().all()

    count = 0
    for approval in stale_approvals:
        # Defense against duplicate processing within the same session
        if approval.status != "pending":
            continue

        approval.status = "expired"
        approval.decided_at = now

        tool = registry.get(approval.tool_name)
        actual_risk_tier = tool.risk_tier if tool else "unknown"

        await write_audit_entry(
            db=db,
            tool_name=approval.tool_name,
            origin=approval.origin,
            risk_tier=actual_risk_tier,
            decision="EXPIRED",
            reason=f"Approval '{approval.id}' expired before execution.",
            args_data=approval.args,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await append_tool_message_to_conversation(
            db=db,
            conversation_id=approval.conversation_id,
            tool_name=approval.tool_name,
            status="expired",
            approval_id=str(approval.id),
            detail=f"Approval '{approval.id}' expired before execution.",
        )
        count += 1

    if count > 0:
        await db.commit()

    return count


async def approve_and_execute(
    approval_id: uuid.UUID,
    db: AsyncSession,
    timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Approve and execute a pending approval.
    Re-verifies arguments hash, unexpired status, and executes exactly once.
    """
    await expire_stale_approvals(db)

    stmt = select(ToolApproval).where(ToolApproval.id == approval_id)
    res = await db.execute(stmt)
    approval = res.scalar_one_or_none()

    if not approval:
        raise ValueError(f"Approval '{approval_id}' not found.")

    if approval.status != "pending":
        if approval.status == "expired":
            raise ValueError(f"Approval '{approval_id}' has expired.")
        raise ValueError(f"Approval '{approval_id}' is '{approval.status}' and cannot be executed.")

    tool = registry.get(approval.tool_name)
    actual_risk_tier = tool.risk_tier if tool else "unknown"

    now = get_utc_now()
    if approval.expires_at < now:
        approval.status = "expired"
        approval.decided_at = now
        await db.commit()
        await write_audit_entry(
            db=db,
            tool_name=approval.tool_name,
            origin=approval.origin,
            risk_tier=actual_risk_tier,
            decision="EXPIRED",
            reason=f"Approval '{approval_id}' expired before execution.",
            args_data=approval.args,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await append_tool_message_to_conversation(
            db=db,
            conversation_id=approval.conversation_id,
            tool_name=approval.tool_name,
            status="expired",
            approval_id=str(approval.id),
            detail=f"Approval '{approval_id}' expired before execution.",
        )
        raise ValueError(f"Approval '{approval_id}' has expired.")

    # Re-verify args hash
    current_hash = compute_args_hash(approval.args)
    if current_hash != approval.args_hash:
        approval.status = "denied"
        approval.decided_at = now
        await db.commit()
        await write_audit_entry(
            db=db,
            tool_name=approval.tool_name,
            origin=approval.origin,
            risk_tier=actual_risk_tier,
            decision="TAMPERED_DENIED",
            reason=f"Security error: arguments hash mismatch for approval '{approval_id}'.",
            args_data=approval.args,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await append_tool_message_to_conversation(
            db=db,
            conversation_id=approval.conversation_id,
            tool_name=approval.tool_name,
            status="denied",
            approval_id=str(approval.id),
            detail=f"Security error: arguments hash mismatch for approval '{approval_id}'.",
        )
        raise ValueError(f"Security error: arguments hash mismatch for approval '{approval_id}'.")

    # Mark as approved / executing to prevent reuse
    approval.status = "approved"
    approval.decided_at = now
    await db.commit()

    if not tool:
        approval.status = "failed"
        await db.commit()
        raise ValueError(f"Tool '{approval.tool_name}' is no longer registered.")

    validated_args = tool.args_model(**approval.args)

    exec_id = str(uuid.uuid4())
    task = asyncio.create_task(tool.handler(validated_args))
    RUNNING_TASKS[exec_id] = task

    try:
        result = await asyncio.wait_for(task, timeout=timeout)
        approval.status = "executed"
        await db.commit()

        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=approval.origin,
            risk_tier=tool.risk_tier,
            decision="APPROVED_AND_EXECUTED",
            reason=f"Approved by user at {now.isoformat()}",
            args_data=approval.args,
            result_data=result,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await append_tool_message_to_conversation(
            db=db,
            conversation_id=approval.conversation_id,
            tool_name=tool.name,
            status="executed",
            approval_id=str(approval.id),
            detail=result,
        )

        return {
            "status": "executed",
            "approval_id": str(approval.id),
            "tool_name": tool.name,
            "result": result,
        }
    except asyncio.TimeoutError:
        err_msg = f"Execution of approved tool '{tool.name}' timed out."
        logger.warning(err_msg)
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=approval.origin,
            risk_tier=tool.risk_tier,
            decision="APPROVED_AND_EXECUTED",
            reason="Approved by user; timed out during execution.",
            args_data=approval.args,
            error=err_msg,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await append_tool_message_to_conversation(
            db=db,
            conversation_id=approval.conversation_id,
            tool_name=tool.name,
            status="error",
            approval_id=str(approval.id),
            detail=err_msg,
        )
        return {"status": "error", "error": err_msg}
    except Exception as exc:
        err_msg = f"Execution failed: {str(exc)}"
        logger.error("Error executing approved tool '%s': %s", tool.name, exc, exc_info=True)
        await write_audit_entry(
            db=db,
            tool_name=tool.name,
            origin=approval.origin,
            risk_tier=tool.risk_tier,
            decision="APPROVED_AND_EXECUTED",
            reason="Approved by user; failed during execution.",
            args_data=approval.args,
            error=err_msg,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await append_tool_message_to_conversation(
            db=db,
            conversation_id=approval.conversation_id,
            tool_name=tool.name,
            status="error",
            approval_id=str(approval.id),
            detail=err_msg,
        )
        return {"status": "error", "error": err_msg}
    finally:
        RUNNING_TASKS.pop(exec_id, None)


async def deny_approval(
    approval_id: uuid.UUID,
    db: AsyncSession,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Deny a pending approval."""
    await expire_stale_approvals(db)

    stmt = select(ToolApproval).where(ToolApproval.id == approval_id)
    res = await db.execute(stmt)
    approval = res.scalar_one_or_none()

    if not approval:
        raise ValueError(f"Approval '{approval_id}' not found.")

    if approval.status != "pending":
        if approval.status == "expired":
            raise ValueError(f"Approval '{approval_id}' has expired and cannot be denied.")
        raise ValueError(f"Approval '{approval_id}' is '{approval.status}' and cannot be denied.")

    tool = registry.get(approval.tool_name)
    actual_risk_tier = tool.risk_tier if tool else "unknown"

    now = get_utc_now()
    if approval.expires_at < now:
        approval.status = "expired"
        approval.decided_at = now
        await write_audit_entry(
            db=db,
            tool_name=approval.tool_name,
            origin=approval.origin,
            risk_tier=actual_risk_tier,
            decision="EXPIRED",
            reason=f"Approval '{approval_id}' expired before execution.",
            args_data=approval.args,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await db.commit()
        raise ValueError(f"Approval '{approval_id}' has expired and cannot be denied.")

    approval.status = "denied"
    approval.decided_at = now
    await db.commit()

    decision_reason = reason or "Explicitly denied by user."
    await write_audit_entry(
        db=db,
        tool_name=approval.tool_name,
        origin=approval.origin,
        risk_tier=actual_risk_tier,
        decision="USER_DENIED",
        reason=decision_reason,
        args_data=approval.args,
        approval_id=approval.id,
        conversation_id=approval.conversation_id,
    )
    await append_tool_message_to_conversation(
        db=db,
        conversation_id=approval.conversation_id,
        tool_name=approval.tool_name,
        status="denied",
        approval_id=str(approval.id),
        detail=decision_reason,
    )

    return {
        "status": "denied",
        "approval_id": str(approval.id),
        "reason": decision_reason,
    }


async def cancel_approval(
    approval_id: uuid.UUID,
    db: AsyncSession,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Cancel a pending approval."""
    await expire_stale_approvals(db)

    stmt = select(ToolApproval).where(ToolApproval.id == approval_id)
    res = await db.execute(stmt)
    approval = res.scalar_one_or_none()

    if not approval:
        raise ValueError(f"Approval '{approval_id}' not found.")

    if approval.status != "pending":
        if approval.status == "expired":
            raise ValueError(f"Approval '{approval_id}' has expired and cannot be cancelled.")
        raise ValueError(f"Approval '{approval_id}' is '{approval.status}' and cannot be cancelled.")

    tool = registry.get(approval.tool_name)
    actual_risk_tier = tool.risk_tier if tool else "unknown"

    now = get_utc_now()
    if approval.expires_at < now:
        approval.status = "expired"
        approval.decided_at = now
        await write_audit_entry(
            db=db,
            tool_name=approval.tool_name,
            origin=approval.origin,
            risk_tier=actual_risk_tier,
            decision="EXPIRED",
            reason=f"Approval '{approval_id}' expired before execution.",
            args_data=approval.args,
            approval_id=approval.id,
            conversation_id=approval.conversation_id,
        )
        await db.commit()
        raise ValueError(f"Approval '{approval_id}' has expired and cannot be cancelled.")

    approval.status = "cancelled"
    approval.decided_at = now
    await db.commit()

    cancel_reason = reason or "Cancelled by user."
    await write_audit_entry(
        db=db,
        tool_name=approval.tool_name,
        origin=approval.origin,
        risk_tier=actual_risk_tier,
        decision="USER_CANCELLED",
        reason=cancel_reason,
        args_data=approval.args,
        approval_id=approval.id,
        conversation_id=approval.conversation_id,
    )
    await append_tool_message_to_conversation(
        db=db,
        conversation_id=approval.conversation_id,
        tool_name=approval.tool_name,
        status="cancelled",
        approval_id=str(approval.id),
        detail=cancel_reason,
    )

    return {
        "status": "cancelled",
        "approval_id": str(approval.id),
        "reason": cancel_reason,
    }


def cancel_running_task(exec_id: str) -> bool:
    """Best-effort cancellation of a running tool task."""
    task = RUNNING_TASKS.get(exec_id)
    if task and not task.done():
        task.cancel()
        return True
    return False
