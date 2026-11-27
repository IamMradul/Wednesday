from typing import Any, Dict
from pydantic import BaseModel
import pytest

from backend.app.core.permissions import decide, normalize_origin
from backend.app.core.tools.registry import Tool


class DummyArgs(BaseModel):
    value: str = "test"


def make_tool(name: str, tier: str, handler=None) -> Tool:
    async def dummy_handler(args: DummyArgs):
        return {"result": args.value}

    return Tool(
        name=name,
        description=f"Test tool {name}",
        args_model=DummyArgs,
        handler=handler or dummy_handler,
        risk_tier=tier,
    )


def test_origin_normalization():
    assert normalize_origin("user") == "user"
    assert normalize_origin("model") == "model"
    assert normalize_origin("external_content") == "external_content"
    assert normalize_origin("  USER  ") == "user"
    assert normalize_origin("unknown_origin") == "external_content"
    assert normalize_origin(None) == "external_content"
    assert normalize_origin("") == "external_content"


def test_permission_matrix_low_tier():
    tool = make_tool("low_tool", "low")
    args = DummyArgs()

    # Low tier allows all origins
    for origin in ["user", "model", "external_content", "unknown"]:
        decision, reason = decide(tool, args, origin=origin)
        assert decision == "ALLOW"


def test_permission_matrix_medium_tier_default_policy():
    tool = make_tool("medium_tool", "medium")
    args = DummyArgs()

    # Default policy for medium tier is REQUIRE_APPROVAL
    for origin in ["user", "model", "external_content"]:
        decision, reason = decide(tool, args, origin=origin)
        assert decision == "REQUIRE_APPROVAL"


def test_permission_matrix_medium_tier_allow_policy():
    tool = make_tool("medium_tool", "medium")
    args = DummyArgs()
    policy = {"medium_tool": "ALLOW"}

    # User and model can get ALLOW when configured in policy
    decision_user, _ = decide(tool, args, origin="user", policy=policy)
    assert decision_user == "ALLOW"

    decision_model, _ = decide(tool, args, origin="model", policy=policy)
    assert decision_model == "ALLOW"

    # Crucial Rule: origin 'external_content' can NEVER get ALLOW above low tier
    decision_ext, _ = decide(tool, args, origin="external_content", policy=policy)
    assert decision_ext == "REQUIRE_APPROVAL"


def test_permission_matrix_high_tier_never_allow():
    tool = make_tool("high_tool", "high")
    args = DummyArgs()

    # Even with policy attempting to ALLOW, high tier must always REQUIRE_APPROVAL
    policy = {"high_tool": "ALLOW"}

    for origin in ["user", "model", "external_content"]:
        decision, reason = decide(tool, args, origin=origin, policy=policy)
        assert decision == "REQUIRE_APPROVAL"
        assert "requires" in reason.lower() and "approval" in reason.lower()


def test_kill_switch_denies_all(monkeypatch):
    import backend.app.core.permissions as perm

    monkeypatch.setattr(perm, "TOOLS_ENABLED", False)

    low_tool = make_tool("low_tool", "low")
    med_tool = make_tool("med_tool", "medium")
    high_tool = make_tool("high_tool", "high")
    args = DummyArgs()

    for tool in [low_tool, med_tool, high_tool]:
        for origin in ["user", "model", "external_content"]:
            decision, reason = perm.decide(tool, args, origin=origin)
            assert decision == "DENY"
            assert "kill switch" in reason.lower()
