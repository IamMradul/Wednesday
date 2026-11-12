import asyncio
import math
import os
import sys
import uuid
from typing import List, Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.core.embeddings import embed_document
from backend.app.core.memory_extractor import CandidateMemory
from backend.app.core.memory_store import (
    EXACT_DUPLICATE_THRESHOLD,
    RECONCILE_THRESHOLD,
    normalize_memory_text,
    reconcile_candidate_with_memories,
)
from backend.app.models import Memory


CASES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "scenario": "Secondary browser with 'also'",
        "old_content": "I use Brave as my browser",
        "old_category": "preference",
        "cand_content": "Also uses Firefox for testing websites",
        "cand_category": "preference",
        "user_message": "I also use Firefox for testing websites",
        "expected": "add",
    },
    {
        "id": 2,
        "scenario": "City change with 'moved to'",
        "old_content": "Lives in Delhi",
        "old_category": "personal",
        "cand_content": "Lives in Mumbai",
        "cand_category": "personal",
        "user_message": "I moved to Mumbai",
        "expected": "replace",
    },
    {
        "id": 3,
        "scenario": "Editor change with 'switched to'",
        "old_content": "Uses VS Code for coding",
        "old_category": "preference",
        "cand_content": "Uses Neovim for all coding",
        "cand_category": "preference",
        "user_message": "I switched to Neovim for all my coding",
        "expected": "replace",
    },
    {
        "id": 4,
        "scenario": "Additional language with 'also'",
        "old_content": "Prefers Python for backend",
        "old_category": "preference",
        "cand_content": "Also likes Go for microservices",
        "cand_category": "preference",
        "user_message": "I also like Go for building microservices",
        "expected": "add",
    },
    {
        "id": 5,
        "scenario": "Role promotion with 'now'",
        "old_content": "Works as a data analyst",
        "old_category": "work",
        "cand_content": "Works as a data scientist",
        "cand_category": "work",
        "user_message": "I got promoted, I am now a data scientist",
        "expected": "replace",
    },
    {
        "id": 6,
        "scenario": "Secondary routine with 'also'",
        "old_content": "Drinks coffee every morning",
        "old_category": "preference",
        "cand_content": "Also drinks green tea in the evening",
        "cand_category": "preference",
        "user_message": "I also drink green tea in the evening",
        "expected": "add",
    },
    {
        "id": 7,
        "scenario": "Relocation with 'no longer / moved'",
        "old_content": "Lives in Bangalore",
        "old_category": "personal",
        "cand_content": "Lives in Pune",
        "cand_category": "personal",
        "user_message": "I no longer live in Bangalore, I moved to Pune",
        "expected": "replace",
    },
    {
        "id": 8,
        "scenario": "Device addition with 'as well as'",
        "old_content": "Uses an iPhone 13",
        "old_category": "hardware",
        "cand_content": "Uses an iPad as well",
        "cand_category": "hardware",
        "user_message": "I use an iPad as well as an iPhone",
        "expected": "add",
    },
    {
        "id": 9,
        "scenario": "Theme switch with 'now use'",
        "old_content": "Prefers light mode",
        "old_category": "preference",
        "cand_content": "Prefers dark mode everywhere",
        "cand_category": "preference",
        "user_message": "I now use dark mode in all apps",
        "expected": "replace",
    },
    {
        "id": 10,
        "scenario": "Redundant hobby restatement",
        "old_content": "Enjoys reading fiction books",
        "old_category": "preference",
        "cand_content": "Enjoys reading fiction books",
        "cand_category": "preference",
        "user_message": "I really enjoy reading fiction books",
        "expected": "skip",
    },
    {
        "id": 11,
        "scenario": "Occasional hobby with 'sometimes / too'",
        "old_content": "Runs 5km on weekends",
        "old_category": "personal",
        "cand_content": "Sometimes cycles on weekends",
        "cand_category": "personal",
        "user_message": "Sometimes I do cycling on weekends too",
        "expected": "add",
    },
    {
        "id": 12,
        "scenario": "Employer switch with 'now work at'",
        "old_content": "Works at Microsoft",
        "old_category": "work",
        "cand_content": "Works at Google",
        "cand_category": "work",
        "user_message": "I quit my job and now work at Google",
        "expected": "replace",
    },
    {
        "id": 13,
        "scenario": "Employer vs Role (new job without role change)",
        "old_content": "Works as a data analyst",
        "old_category": "work",
        "cand_content": "Got a new job at a fintech startup",
        "cand_category": "work",
        "user_message": "I got a new job at a fintech startup",
        "expected": "add",
    },
    {
        "id": 14,
        "scenario": "City vs Country travel",
        "old_content": "Lives in Mumbai",
        "old_category": "personal",
        "cand_content": "Travelling to Japan for a conference",
        "cand_category": "personal",
        "user_message": "I am travelling to Japan next week for a tech conference",
        "expected": "add",
    },
    {
        "id": 15,
        "scenario": "Phone model upgrade",
        "old_content": "Uses an iPhone 13",
        "old_category": "hardware",
        "cand_content": "Uses an iPhone 16 Pro",
        "cand_category": "hardware",
        "user_message": "I upgraded to an iPhone 16 Pro today",
        "expected": "replace",
    },
    {
        "id": 16,
        "scenario": "Editor switch",
        "old_content": "Uses Sublime Text",
        "old_category": "preference",
        "cand_content": "Uses Neovim",
        "cand_category": "preference",
        "user_message": "I completely switched to Neovim for all editing",
        "expected": "replace",
    },
    {
        "id": 17,
        "scenario": "Diet addition",
        "old_content": "Is vegetarian",
        "old_category": "personal",
        "cand_content": "Eats gluten-free bread",
        "cand_category": "personal",
        "user_message": "I started eating gluten-free bread recently",
        "expected": "add",
    },
    {
        "id": 18,
        "scenario": "Pet addition",
        "old_content": "Has a Golden Retriever named Cooper",
        "old_category": "personal",
        "cand_content": "Adopted a rescue kitten",
        "cand_category": "personal",
        "user_message": "We adopted a rescue kitten yesterday",
        "expected": "add",
    },
    {
        "id": 19,
        "scenario": "Browser switch (Brave to Edge)",
        "old_content": "I use Brave as my browser",
        "old_category": "preference",
        "cand_content": "Uses Edge as main browser",
        "cand_category": "preference",
        "user_message": "I switched from Brave to Edge as my main browser",
        "expected": "replace",
    },
    {
        "id": 20,
        "scenario": "Near-duplicate restatement (tea)",
        "old_content": "Likes tea",
        "old_category": "preference",
        "cand_content": "Really likes tea",
        "cand_category": "preference",
        "user_message": "I really like tea",
        "expected": "skip",
    },
    {
        "id": 21,
        "scenario": "Editor switch (VS Code to Zed)",
        "old_content": "Uses VS Code as editor",
        "old_category": "preference",
        "cand_content": "Uses Zed as primary editor",
        "cand_category": "preference",
        "user_message": "I switched from VS Code to Zed as my editor",
        "expected": "replace",
    },
    {
        "id": 22,
        "scenario": "Phone switch (Samsung to Pixel)",
        "old_content": "Uses a Samsung Galaxy phone",
        "old_category": "hardware",
        "cand_content": "Uses a Google Pixel phone",
        "cand_category": "hardware",
        "user_message": "I replaced my Samsung Galaxy with a Google Pixel",
        "expected": "replace",
    },
]


async def run_eval():
    print("=" * 80)
    print("RUNNING RECONCILIATION EVALUATION AGAINST QWEN3:4B-INSTRUCT")
    print("=" * 80)
    print(f"{'#':<3} | {'Scenario':<32} | {'Expected':<8} | {'Actual':<8} | {'Status'}")
    print("-" * 80)

    passed_count = 0
    failed_count = 0

    for case in CASES:
        old_id = uuid.uuid4()
        old_mem = Memory(
            id=old_id,
            category=case["old_category"],
            content=case["old_content"],
            importance=3,
            source="user_stated",
        )
        candidate = CandidateMemory(
            category=case["cand_category"],
            content=case["cand_content"],
            importance=3,
        )

        action, replaces_id = await reconcile_candidate_with_memories(
            candidate=candidate,
            related_memories=[old_mem],
            user_message=case["user_message"],
        )

        is_pass = (action == case["expected"])
        if case["expected"] == "replace" and action == "replace":
            is_pass = is_pass and (replaces_id == old_id)

        status_str = "PASS" if is_pass else "FAIL"
        if is_pass:
            passed_count += 1
        else:
            failed_count += 1

        print(f"{case['id']:<3} | {case['scenario']:<32} | {case['expected']:<8} | {action:<8} | {status_str}")

    print("=" * 80)
    print(f"Results: Total: {len(CASES)} | Passed: {passed_count} | Failed: {failed_count}")
    print("=" * 80)

    return failed_count


def cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


PIPELINE_CASES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "scenario": "Brave -> Edge (transition phrase)",
        "old_content": "I use Brave as my browser",
        "cand_content": "Switched from Brave to Edge as main browser",
        "user_message": "I switched from Brave to Edge as my main browser",
        "expected_path": "reconciler",
        "expected_decision": "replace",
    },
    {
        "id": 2,
        "scenario": "Brave -> Edge (clean new state)",
        "old_content": "I use Brave as my browser",
        "cand_content": "Uses Edge as main browser",
        "user_message": "I switched from Brave to Edge as my main browser",
        "expected_path": "reconciler",
        "expected_decision": "replace",
    },
    {
        "id": 3,
        "scenario": "Exact duplicate text (diff case/punct)",
        "old_content": "Prefers dark mode everywhere.",
        "cand_content": "  prefers dark mode everywhere! ",
        "user_message": "I prefer dark mode everywhere",
        "expected_path": "exact_duplicate",
        "expected_decision": "skip",
    },
    {
        "id": 4,
        "scenario": "Near-duplicate restatement (tea)",
        "old_content": "Likes tea",
        "cand_content": "Really likes tea",
        "user_message": "I really like tea",
        "expected_path": "reconciler",
        "expected_decision": "skip",
    },
    {
        "id": 5,
        "scenario": "Editor switch (VS Code to Zed)",
        "old_content": "Uses VS Code as editor",
        "cand_content": "Uses Zed as primary editor",
        "user_message": "I switched from VS Code to Zed as my editor",
        "expected_path": "reconciler",
        "expected_decision": "replace",
    },
    {
        "id": 6,
        "scenario": "Phone switch (Samsung to Pixel)",
        "old_content": "Uses a Samsung Galaxy phone",
        "cand_content": "Uses a Google Pixel phone",
        "user_message": "I replaced my Samsung Galaxy with a Google Pixel",
        "expected_path": "reconciler",
        "expected_decision": "replace",
    },
    {
        "id": 7,
        "scenario": "Unrelated fact (low similarity)",
        "old_content": "Lives in Mumbai",
        "cand_content": "Enjoys classical music",
        "user_message": "I enjoy listening to classical music",
        "expected_path": "no_match",
        "expected_decision": "add",
    },
]


async def run_pipeline_eval() -> int:
    print("\n" + "=" * 80)
    print("RUNNING FULL PIPELINE DECISION EVALUATION (EMBEDDINGS + SIM GATE + RECONCILER)")
    print("=" * 80)
    print(f"{'#':<2} | {'Scenario':<37} | {'Sim':<6} | {'Path':<15} | {'Decision':<8} | {'Status'}")
    print("-" * 80)

    failed_count = 0

    for case in PIPELINE_CASES:
        old_id = uuid.uuid4()
        old_mem = Memory(
            id=old_id,
            category="preference",
            content=case["old_content"],
            importance=3,
            source="user_stated",
        )
        candidate = CandidateMemory(
            category="preference",
            content=case["cand_content"],
            importance=3,
        )

        cand_vec = await embed_document(candidate.content)
        old_vec = await embed_document(old_mem.content)
        similarity = cosine_sim(cand_vec, old_vec)

        cand_norm = normalize_memory_text(candidate.content)
        old_norm = normalize_memory_text(old_mem.content)
        is_text_match = (cand_norm == old_norm)

        if similarity < RECONCILE_THRESHOLD:
            path_taken = "no_match"
            decision = "add"
        elif similarity >= EXACT_DUPLICATE_THRESHOLD or is_text_match:
            path_taken = "exact_duplicate"
            decision = "skip"
        else:
            path_taken = "reconciler"
            action, _ = await reconcile_candidate_with_memories(
                candidate=candidate,
                related_memories=[old_mem],
                user_message=case["user_message"],
            )
            decision = action

        is_pass = (path_taken == case["expected_path"]) and (decision == case["expected_decision"])
        if not is_pass:
            failed_count += 1
        status_str = "PASS" if is_pass else "FAIL"

        print(
            f"{case['id']:<2} | {case['scenario']:<37} | {similarity:<6.4f} | {path_taken:<15} | {decision:<8} | {status_str}"
        )

    print("=" * 80)
    print(f"Pipeline Results: Total: {len(PIPELINE_CASES)} | Passed: {len(PIPELINE_CASES) - failed_count} | Failed: {failed_count}")
    print("=" * 80)
    return failed_count


async def main():
    fail1 = await run_eval()
    fail2 = await run_pipeline_eval()
    if fail1 > 0 or fail2 > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    asyncio.run(main())

