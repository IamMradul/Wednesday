import hmac
import os
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.database import get_db
from backend.app.core.tools.demo_tools import register_demo_tools
from backend.app.core.tools.executor import (
    approve_and_execute,
    cancel_approval,
    deny_approval,
    execute_tool,
    expire_stale_approvals,
)
from backend.app.core.tools.registry import registry
from backend.app.models.audit_log import AuditLog
from backend.app.models.tool_approval import ToolApproval

router = APIRouter(tags=["tools"])

# Ensure standard demo tools are registered
register_demo_tools()


def verify_api_token(authorization: Optional[str] = Header(None)) -> str:
    """
    Authenticate requests using Bearer token.
    Fails closed (HTTP 500) if API_TOKEN is unset in the environment.
    Returns 401 if missing, malformed, or invalid token.
    """
    configured_token = os.getenv("API_TOKEN")
    if not configured_token or not configured_token.strip():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server security configuration error: API_TOKEN is not configured. Tools routes are locked.",
        )

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provided_token = parts[1]
    if not hmac.compare_digest(provided_token, configured_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return provided_token


# --- Schemas ---
class ToolInfo(BaseModel):
    name: str
    description: str
    risk_tier: str
    flags: List[str]
    args_schema: Dict[str, Any]


class ExecuteToolRequest(BaseModel):
    tool_name: str
    args: Dict[str, Any] = Field(default_factory=dict)
    conversation_id: Optional[uuid.UUID] = None


class ApprovalResponse(BaseModel):
    id: uuid.UUID
    tool_name: str
    args: Dict[str, Any]
    origin: str
    status: str
    created_at: datetime
    expires_at: datetime
    decided_at: Optional[datetime] = None
    conversation_id: Optional[uuid.UUID] = None


class AuditLogResponse(BaseModel):
    id: uuid.UUID
    timestamp: datetime
    tool_name: str
    origin: str
    risk_tier: str
    decision: str
    reason: str
    args_summary: str
    result_summary: Optional[str] = None
    approval_id: Optional[uuid.UUID] = None
    conversation_id: Optional[uuid.UUID] = None
    error: Optional[str] = None


# --- Endpoints ---

@router.get("/tools", response_model=List[ToolInfo], dependencies=[Depends(verify_api_token)])
async def list_registered_tools():
    """List all registered tools with their risk tiers, descriptions, and arguments schema."""
    tools = registry.list_tools()
    return [
        ToolInfo(
            name=t.name,
            description=t.description,
            risk_tier=t.risk_tier,
            flags=sorted(list(t.flags)),
            args_schema=t.args_model.model_json_schema(),
        )
        for t in tools
    ]


@router.post("/tools/execute", dependencies=[Depends(verify_api_token)])
async def execute_tool_endpoint(
    request: ExecuteToolRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Execute a tool or create a pending approval request.
    Note: For direct authenticated API calls from the user, origin is forced to 'user'.
    The future LLM orchestrator will internally pass 'model' or 'external_content'.
    """
    result = await execute_tool(
        tool_name=request.tool_name,
        args=request.args,
        origin="user",
        conversation_id=request.conversation_id,
        db=db,
    )
    return result


@router.get("/approvals", response_model=List[ApprovalResponse], dependencies=[Depends(verify_api_token)])
async def list_approvals(
    status: Optional[str] = Query(None, description="Filter by status (e.g. pending, approved, denied, expired, cancelled, executed)"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """List tool approval requests, optionally filtered by status."""
    await expire_stale_approvals(db)
    stmt = select(ToolApproval).order_by(ToolApproval.created_at.desc()).offset(offset).limit(limit)
    if status:
        stmt = stmt.where(ToolApproval.status == status)

    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/approvals/{approval_id}", response_model=ApprovalResponse, dependencies=[Depends(verify_api_token)])
async def get_approval(
    approval_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get details of a single approval request."""
    await expire_stale_approvals(db)
    approval = await db.get(ToolApproval, approval_id)
    if not approval:
        raise HTTPException(status_code=404, detail=f"Approval '{approval_id}' not found.")
    return approval


@router.post("/approvals/{approval_id}/approve", dependencies=[Depends(verify_api_token)])
async def approve_approval_endpoint(
    approval_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Approve and execute a pending tool approval."""
    try:
        await expire_stale_approvals(db)
        res = await approve_and_execute(approval_id=approval_id, db=db)
        return res
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))


@router.post("/approvals/{approval_id}/deny", dependencies=[Depends(verify_api_token)])
async def deny_approval_endpoint(
    approval_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Deny a pending tool approval."""
    try:
        await expire_stale_approvals(db)
        res = await deny_approval(approval_id=approval_id, db=db)
        return res
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))


@router.post("/approvals/{approval_id}/cancel", dependencies=[Depends(verify_api_token)])
async def cancel_approval_endpoint(
    approval_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Cancel a pending tool approval."""
    try:
        await expire_stale_approvals(db)
        res = await cancel_approval(approval_id=approval_id, db=db)
        return res
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))


@router.get("/audit-log", response_model=List[AuditLogResponse], dependencies=[Depends(verify_api_token)])
async def list_audit_log(
    tool_name: Optional[str] = Query(None, description="Filter by tool name"),
    decision: Optional[str] = Query(None, description="Filter by decision"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """Read-only append-only audit log."""
    stmt = select(AuditLog).order_by(AuditLog.timestamp.desc()).offset(offset).limit(limit)
    if tool_name:
        stmt = stmt.where(AuditLog.tool_name == tool_name)
    if decision:
        stmt = stmt.where(AuditLog.decision == decision)

    result = await db.execute(stmt)
    return result.scalars().all()

