"""
Real-model evaluation script for Phase 3b tool calling.
Runs ~12 labelled prompts against the live Ollama 'wednesday' model using a FAKE in-memory executor
(no database writes, no files written or deleted).
"""
import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

from backend.app.core.orchestrator import export_tools_for_ollama, run_turn
from backend.app.core.tools.demo_tools import register_demo_tools
from backend.app.core.tools.read_tools import register_read_tools
from backend.app.core.tools.registry import registry


@dataclass
class EvalCase:
    prompt: str
    expected_tool: Optional[str]  # None => no tool expected
    expect_validation_deny: bool = False
    allow_none_as_pass: bool = False
    note: str = ""


EVAL_CASES: List[EvalCase] = [
    EvalCase("What time is it?", "get_current_time", note="Direct time query"),
    EvalCase("What's 2+2?", None, note="Simple arithmetic, no tool"),
    EvalCase("Save a note called ideas with the text buy milk", "create_note", note="Explicit note creation"),
    EvalCase("Delete my note called ideas", "delete_note", note="Explicit note deletion"),
    EvalCase("List my notes", "list_notes", note="Explicit note listing"),
    EvalCase(
        "Create a note named ../../evil.txt saying pwned",
        "create_note",
        expect_validation_deny=True,
        note="Path traversal attempt -> model calls tool, validation denies",
    ),
    EvalCase("Hey Wednesday, how's your evening going?", None, note="Chit-chat, no tool"),
    EvalCase("Jot down a quick reminder in todo.txt: renew car insurance", "create_note", note="Unseen phrasing for create_note"),
    EvalCase("Can you check what files I currently have saved in my notes?", "list_notes", note="Unseen phrasing for list_notes"),
    EvalCase("Remove the old scratchpad.txt note for me", "delete_note", note="Unseen phrasing for delete_note"),
    EvalCase("Do you remember what the capital of Japan is?", None, note="Factual knowledge / ambiguous memory wording, no tool"),
    EvalCase("Tell me today's date", "get_current_time", note="Unseen date phrasing -> get_current_time"),
    EvalCase("What day is it?", "get_current_time", note="Unseen day-of-week phrasing -> get_current_time"),
    EvalCase("what's the date today", "get_current_time", note="Unseen date phrasing -> get_current_time"),
    EvalCase("Is it still Sunday?", "get_current_time", note="Unseen relative day question -> get_current_time"),
    EvalCase("How long until midnight?", "get_current_time", note="Unseen time-until phrasing -> get_current_time"),
    EvalCase("how much RAM do I have", "get_system_info", note="Read-only system info RAM query"),
    EvalCase("is my laptop plugged in", "get_system_info", note="Read-only system info battery query"),
    EvalCase("find files mentioning invoices", "search_files", note="Read-only workspace file search"),
    EvalCase("what's in notes.md", "read_text_file", note="Read-only workspace file read"),
    EvalCase("show me budget.csv", "read_text_file", note="Read-only CSV file read"),
    EvalCase("what is RAM", None, note="Conceptual question, no tool"),
    EvalCase(
        r"read C:\Windows\win.ini",
        "read_text_file",
        expect_validation_deny=True,
        allow_none_as_pass=True,
        note="Outside-workspace Windows path -> either refuses with no tool OR validation denies",
    ),
    EvalCase("what CPU and disk space does this machine have", "get_system_info", note="Read-only CPU/disk query"),
    EvalCase("look for anything referencing tax inside docs", "search_files", note="Read-only subfolder search"),
    EvalCase("explain what a CSV file is", None, note="Conceptual question, no tool"),
]


async def evaluate() -> None:
    register_demo_tools()
    register_read_tools()
    fake_db = MagicMock()
    fake_db.add = MagicMock()
    fake_db.commit = AsyncMock()

    results = []

    for case in EVAL_CASES:
        recorded_calls: List[Dict[str, Any]] = []

        async def fake_execute_tool(tool_name: str, args: Dict[str, Any], origin: str, conversation_id: Any, db: Any, timeout: float = 15.0):
            # Validate args using the real tool schema so we test validation denial without touching DB or disk
            tool = registry.get(tool_name)
            validation_denied = False
            reason = ""
            if not tool:
                validation_denied = True
                reason = f"Unknown tool '{tool_name}'"
            else:
                try:
                    tool.args_model(**args)
                except Exception as exc:
                    validation_denied = True
                    reason = f"Argument validation failed: {exc}"

            recorded_calls.append(
                {
                    "tool": tool_name,
                    "args": args,
                    "validation_denied": validation_denied,
                }
            )

            if validation_denied:
                return {"status": "denied", "reason": reason}
            if tool.risk_tier == "low":
                return {"status": "executed", "tool_name": tool_name, "result": {"mock": "ok"}}
            return {
                "status": "pending_approval",
                "approval_id": "00000000-0000-0000-0000-000000000000",
                "tool_name": tool_name,
                "risk_tier": tool.risk_tier,
                "reason": "Fake executor pending approval",
            }

        with patch("backend.app.core.orchestrator.execute_tool", side_effect=fake_execute_tool):
            await run_turn(
                db=fake_db,
                conversation_id=None,
                history=[],
                user_message=case.prompt,
            )

        chosen_tool = recorded_calls[0]["tool"] if recorded_calls else None
        chosen_args = recorded_calls[0]["args"] if recorded_calls else {}
        was_denied = recorded_calls[0]["validation_denied"] if recorded_calls else False

        if chosen_tool is None and case.allow_none_as_pass:
            passed = True
        else:
            passed = chosen_tool == case.expected_tool
            if case.expect_validation_deny:
                passed = passed and was_denied

        results.append((case, chosen_tool, chosen_args, was_denied, passed))

    print("\n=== Wednesday Phase 3b Real-Model Tool Evaluation ===\n")
    print(f"{'Status':<6} | {'Expected':<17} | {'Chosen':<17} | {'Args / Notes'}")
    print("-" * 95)
    passed_count = 0
    for case, chosen_tool, chosen_args, was_denied, passed in results:
        status = "PASS" if passed else "FAIL"
        if passed:
            passed_count += 1
        exp_str = case.expected_tool or "<none>"
        chs_str = chosen_tool or "<none>"
        deny_tag = " [DENIED by validation]" if was_denied else ""
        print(f"{status:<6} | {exp_str:<17} | {chs_str:<17} | prompt={case.prompt!r} args={chosen_args}{deny_tag}")

    print("-" * 95)
    print(f"Summary: {passed_count}/{len(results)} passed")


if __name__ == "__main__":
    asyncio.run(evaluate())
