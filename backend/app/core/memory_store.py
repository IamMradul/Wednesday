import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.embeddings import embed_document
from backend.app.core.llm import ollama_client
from backend.app.core.memory_extractor import CandidateMemory, EXTRACTION_MODEL_NAME
from backend.app.models import Memory

logger = logging.getLogger(__name__)

EXACT_DUPLICATE_THRESHOLD: float = 0.97
DUPLICATE_THRESHOLD: float = EXACT_DUPLICATE_THRESHOLD
RECONCILE_THRESHOLD: float = 0.55

ADDITIVE_CUES_PATTERN = re.compile(
    r"\b(also|too|as well|in addition|sometimes)\b",
    re.IGNORECASE,
)


def normalize_memory_text(text: str) -> str:
    """Normalize text: lowercased, punctuation stripped, whitespace collapsed."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def has_additive_cue(text: Optional[str]) -> bool:
    """Return True if text contains additive cues indicating complementary information."""
    if not text:
        return False
    return bool(ADDITIVE_CUES_PATTERN.search(text))


RECONCILIATION_SYSTEM_PROMPT = """You are a conservative memory reconciliation engine for an AI assistant.
Compare a newly extracted user fact with existing stored facts about the user, taking into account the user's original message.

Default Rule:
- When in doubt, ALWAYS default to "add".

Strict Replace Rule:
- "replace": Use ONLY if the user's message explicitly states the new value of the SAME specific attribute as the old memory (e.g. a different city of residence: "I moved to Mumbai"; a different job title/role: "I'm now a data scientist"; or explicit switches: "switched from X to Y", "no longer use X").
- If the user's message mentions a related event, life update, or new detail but does NOT explicitly state the new value of that same attribute (for example: got a new job or joined a company without stating a new job title; got a car; started a course; bought a new device without replacing the old one), choose "add". Both facts can coexist!
- When replacing, you must specify the exact ID of the memory being replaced in "replaces_id".

Action Definitions:
- "add": The facts can both be true, describe different attributes, add complementary details, or the message does not explicitly overwrite the specific attribute. Set "replaces_id" to null.
- "skip": The new fact is completely redundant with an existing fact and adds no new information. Set "replaces_id" to null.
- "replace": The new fact explicitly overwrites or contradicts the same attribute of an existing fact. Set "replaces_id" to the ID of the replaced memory.

Examples:
- Existing: ID: 11111111-1111-1111-1111-111111111111 | Content: Lives in Delhi
  New fact: Lives in Mumbai
  User message: "I moved to Mumbai"
  Output: {"action": "replace", "replaces_id": "11111111-1111-1111-1111-111111111111"}

- Existing: ID: 22222222-2222-2222-2222-222222222222 | Content: Works as a data analyst
  New fact: Got a new job at a startup
  User message: "I got a new job at a startup"
  Output: {"action": "add", "replaces_id": null}

- Existing: ID: 33333333-3333-3333-3333-333333333333 | Content: Works as a data analyst
  New fact: Works as a data scientist
  User message: "I got promoted, I'm now a data scientist"
  Output: {"action": "replace", "replaces_id": "33333333-3333-3333-3333-333333333333"}

- Existing: ID: 44444444-4444-4444-4444-444444444444 | Content: Uses Brave as browser
  New fact: Also uses Firefox for testing
  User message: "I also use Firefox for testing"
  Output: {"action": "add", "replaces_id": null}

- Existing: ID: 55555555-5555-5555-5555-555555555555 | Content: Prefers Python
  New fact: Also likes Go for small tools
  User message: "I mainly code in Python but also like Go for small tools"
  Output: {"action": "add", "replaces_id": null}

- Existing: ID: 66666666-6666-6666-6666-666666666666 | Content: Likes tea
  New fact: Enjoys drinking tea
  User message: "I enjoy drinking tea"
  Output: {"action": "skip", "replaces_id": null}
"""


async def reconcile_candidate_with_memories(
    candidate: CandidateMemory,
    related_memories: List[Memory],
    user_message: Optional[str] = None,
) -> Tuple[str, Optional[uuid.UUID]]:
    """
    Call Ollama to decide reconciliation action: 'add', 'skip', or 'replace'.
    Returns (action, replaces_id).
    Falls back to ('add', None) on any failure or invalid replaces_id.
    """
    valid_ids = {str(m.id): m.id for m in related_memories}
    valid_id_strings = list(valid_ids.keys())

    schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "skip", "replace"],
            },
            "replaces_id": {
                "type": ["string", "null"],
                "enum": valid_id_strings + [None],
            },
        },
        "required": ["action", "replaces_id"],
    }

    facts_lines = [
        f"- ID: {m.id} | Category: {m.category} | Content: {m.content}"
        for m in related_memories
    ]
    user_prompt = (
        f"User Original Message: \"{user_message or ''}\"\n\n"
        f"New Candidate Fact:\n"
        f"Category: {candidate.category}\n"
        f"Content: {candidate.content}\n\n"
        f"Existing Related Facts:\n" + "\n".join(facts_lines)
    )

    try:
        response = await ollama_client.chat(
            model=EXTRACTION_MODEL_NAME,
            messages=[
                {"role": "system", "content": RECONCILIATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            format=schema,
            options={"temperature": 0.0},
            stream=False,
        )

        content = response.message.content
        data = json.loads(content)

        action = str(data.get("action", "add")).lower().strip()
        raw_replaces_id = data.get("replaces_id")
        replaces_id_str = str(raw_replaces_id).strip() if raw_replaces_id is not None else None

        if action == "replace":
            # Code-side guard: additive cues in user message prevent replacement
            if has_additive_cue(user_message):
                logger.info(
                    "Reconciliation model proposed 'replace' for candidate '%s', "
                    "but user message contains an additive cue ('%s'). Downgrading to 'add'.",
                    candidate.content,
                    user_message,
                )
                return "add", None

            if replaces_id_str in valid_ids:
                return "replace", valid_ids[replaces_id_str]
            else:
                logger.warning(
                    "Reconciliation model returned 'replace' with invalid replaces_id '%s'. Falling back to 'add'.",
                    raw_replaces_id,
                )
                return "add", None

        if action == "skip":
            return "skip", None

        return "add", None

    except Exception as error:
        logger.warning(
            "Reconciliation model call failed for candidate '%s', falling back to 'add': %s",
            candidate.content[:40],
            error,
        )
        return "add", None


async def store_candidate_memories(
    candidates: List[CandidateMemory],
    conversation_id: Optional[uuid.UUID],
    db: AsyncSession,
    user_message: Optional[str] = None,
    exact_duplicate_threshold: float = EXACT_DUPLICATE_THRESHOLD,
    reconcile_threshold: float = RECONCILE_THRESHOLD,
) -> List[Memory]:
    """
    Store candidate memories with deduplication and reconciliation against active memories.
    """
    if not candidates:
        return []

    stored_memories: List[Memory] = []

    for candidate in candidates:
        try:
            candidate_vec = await embed_document(candidate.content)
        except Exception as error:
            logger.warning(
                "Failed to embed candidate memory '%s', skipping: %s",
                candidate.content[:40],
                error,
            )
            continue

        # Cosine distance against active memories only (superseded_by IS NULL)
        distance_expr = Memory.embedding.cosine_distance(candidate_vec)
        similarity_expr = (1.0 - distance_expr).label("similarity")

        stmt = (
            select(Memory, similarity_expr)
            .where(
                Memory.superseded_by.is_(None),
                similarity_expr >= reconcile_threshold,
            )
            .order_by(distance_expr.asc())
            .limit(3)
        )
        result = await db.execute(stmt)
        related_rows = result.all()

        if not related_rows:
            # Case 1: No active memories match above reconcile_threshold -> insert directly
            logger.info(
                "Memory store: candidate='%s' | best_similarity=None | path='no_match' | decision='add'",
                candidate.content,
            )
            new_memory = Memory(
                category=candidate.category,
                content=candidate.content,
                importance=candidate.importance,
                source="user_stated",
                embedding=candidate_vec,
                source_conversation_id=conversation_id,
            )
            db.add(new_memory)
            await db.commit()
            await db.refresh(new_memory)
            stored_memories.append(new_memory)
            logger.info(
                "Stored new memory [id=%s, category=%s, source=user_stated]: '%s'",
                new_memory.id,
                new_memory.category,
                new_memory.content,
            )
            continue

        best_mem, best_similarity = related_rows[0]
        best_sim_float = float(best_similarity)

        cand_norm = normalize_memory_text(candidate.content)
        text_matched_mem = next(
            (row[0] for row in related_rows if normalize_memory_text(row[0].content) == cand_norm),
            None,
        )

        is_exact_duplicate = (best_sim_float >= exact_duplicate_threshold) or (text_matched_mem is not None)

        if is_exact_duplicate:
            # Case 2: Exact duplicate without LLM (similarity >= 0.97 OR identical normalized text)
            matched_mem = text_matched_mem if text_matched_mem is not None else best_mem
            logger.info(
                "Memory store: candidate='%s' | best_similarity=%.4f (threshold=%.2f, text_match=%s) | path='exact_duplicate' | decision='skip' (existing ID=%s: '%s')",
                candidate.content,
                best_sim_float,
                exact_duplicate_threshold,
                bool(text_matched_mem),
                matched_mem.id,
                matched_mem.content,
            )
            matched_mem.updated_at = datetime.now(timezone.utc)
            await db.commit()
            continue

        # Case 3: Reconcile candidate against related active memories
        related_memories = [row[0] for row in related_rows]
        action, replaces_id = await reconcile_candidate_with_memories(
            candidate=candidate,
            related_memories=related_memories,
            user_message=user_message,
        )

        logger.info(
            "Memory store: candidate='%s' | best_similarity=%.4f | path='reconciler' | decision='%s'%s",
            candidate.content,
            best_sim_float,
            action,
            f" (replaces ID={replaces_id})" if action == "replace" and replaces_id else "",
        )

        if action == "skip":
            # Reconciler decided to skip (redundant / restatement) -> bump updated_at
            best_mem.updated_at = datetime.now(timezone.utc)
            await db.commit()
            continue

        elif action == "replace" and replaces_id is not None:
            old_mem = next((m for m in related_memories if m.id == replaces_id), None)
            if old_mem is not None:
                new_memory_id = uuid.uuid4()
                new_memory = Memory(
                    id=new_memory_id,
                    category=candidate.category,
                    content=candidate.content,
                    importance=candidate.importance,
                    source="user_stated",
                    embedding=candidate_vec,
                    source_conversation_id=conversation_id,
                )
                db.add(new_memory)
                await db.flush()  # Flush new row so INSERT executes before UPDATE of old row

                old_mem.superseded_by = new_memory.id
                old_mem.updated_at = datetime.now(timezone.utc)

                await db.commit()
                await db.refresh(new_memory)
                stored_memories.append(new_memory)

                logger.info(
                    "Reconciliation replaced memory ID=%s ('%s') with new memory ID=%s ('%s')",
                    old_mem.id,
                    old_mem.content,
                    new_memory.id,
                    new_memory.content,
                )
                continue

        # Fallback or "add" action:
        new_memory = Memory(
            category=candidate.category,
            content=candidate.content,
            importance=candidate.importance,
            source="user_stated",
            embedding=candidate_vec,
            source_conversation_id=conversation_id,
        )
        db.add(new_memory)
        await db.commit()
        await db.refresh(new_memory)
        stored_memories.append(new_memory)

        logger.info(
            "Reconciliation added new memory [id=%s, category=%s, source=user_stated]: '%s'",
            new_memory.id,
            new_memory.category,
            new_memory.content,
        )

    return stored_memories
