import os
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, ValidationError

from backend.app.core.tools.registry import Tool

Decision = Literal["ALLOW", "REQUIRE_APPROVAL", "DENY"]
Origin = Literal["user", "model", "external_content"]

VALID_ORIGINS = {"user", "model", "external_content"}

# Global kill switch (can also be toggled via environment or at runtime)
TOOLS_ENABLED: bool = os.getenv("TOOLS_ENABLED", "true").lower() in ("true", "1", "yes")


def is_tools_enabled() -> bool:
    """Return True if tools are enabled via both module flag and environment."""
    if not TOOLS_ENABLED:
        return False
    return os.getenv("TOOLS_ENABLED", "true").lower() in ("true", "1", "yes")

# Default policy table for medium-tier tools: tool_name -> "ALLOW" | "REQUIRE_APPROVAL"
# If not specified in the policy table, medium tier defaults to "REQUIRE_APPROVAL".
DEFAULT_POLICY_TABLE: Dict[str, Literal["ALLOW", "REQUIRE_APPROVAL"]] = {
    # e.g., "create_note": "REQUIRE_APPROVAL"
}


def normalize_origin(raw_origin: Optional[str]) -> Origin:
    """Normalize origin string; default to 'external_content' if unknown or empty."""
    if not raw_origin:
        return "external_content"
    cleaned = str(raw_origin).strip().lower()
    if cleaned in VALID_ORIGINS:
        return cleaned  # type: ignore[return-value]
    return "external_content"


def decide(
    tool: Tool,
    validated_args: BaseModel,
    origin: Optional[str] = None,
    policy: Optional[Dict[str, Literal["ALLOW", "REQUIRE_APPROVAL"]]] = None,
) -> tuple[Decision, str]:
    """
    Deterministic permission decision engine. Plain Python code.
    The LLM never influences or overrides this decision.
    
    Returns (decision, reason).
    """
    # 1. Global kill switch check
    if not is_tools_enabled():
        return "DENY", "Tools are globally disabled by administrator kill switch."

    active_origin = normalize_origin(origin)
    active_policy = policy if policy is not None else DEFAULT_POLICY_TABLE

    tier = tool.risk_tier

    # 2. Origin 'external_content' restrictions:
    # Rule: origin 'external_content' can never get ALLOW above low tier
    if active_origin == "external_content":
        if tier == "low":
            return "ALLOW", "Low-risk tool allowed for external content."
        elif tier == "medium":
            return "REQUIRE_APPROVAL", "Medium-risk tool requires user approval for external content origin."
        elif tier == "high":
            return "REQUIRE_APPROVAL", "High-risk tool requires user approval for external content origin."
        return "DENY", f"Unrecognized risk tier '{tier}'."

    # 3. High tier: always REQUIRE_APPROVAL, never configurable to ALLOW
    if tier == "high":
        return "REQUIRE_APPROVAL", f"Tool '{tool.name}' is high-risk and always requires approval."

    # 4. Low tier: always ALLOW
    if tier == "low":
        return "ALLOW", f"Tool '{tool.name}' is low-risk and automatically allowed."

    # 5. Medium tier: configurable via policy table (default: REQUIRE_APPROVAL)
    if tier == "medium":
        tool_policy = active_policy.get(tool.name, "REQUIRE_APPROVAL")
        if tool_policy == "ALLOW":
            return "ALLOW", f"Tool '{tool.name}' is medium-risk and permitted by policy for origin '{active_origin}'."
        return "REQUIRE_APPROVAL", f"Tool '{tool.name}' is medium-risk and requires approval by policy."

    return "DENY", f"Unrecognized risk tier '{tier}' for tool '{tool.name}'."

