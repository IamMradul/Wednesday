import json
import logging
import re
from typing import List, Optional

from pydantic import BaseModel, Field

from backend.app.core.llm import ollama_client

logger = logging.getLogger(__name__)

EXTRACTION_MODEL_NAME = "qwen3:4b-instruct"
MAX_ITEMS_PER_MESSAGE = 3
MIN_CONTENT_LENGTH = 8
MAX_CONTENT_LENGTH = 200

ALLOWED_CATEGORIES = {
    "personal",
    "preference",
    "project",
    "hardware",
    "work",
    "relationship",
    "goal",
    "other",
}

SECRET_PATTERNS = [
    re.compile(r"\b(sk-[a-zA-Z0-9_\-]{20,})\b", re.IGNORECASE),
    re.compile(r"\b(gh[pousr]_[a-zA-Z0-9]{20,})\b", re.IGNORECASE),
    re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    re.compile(r"\beyJ[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}\b"),
    re.compile(
        r"\b(api[_-]?key|secret|password|passwd|token|bearer|pin|auth[_-]?key)\b\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(password|passwd|secret|api[_-]?key|token)\s+(is|are)\s+\S+",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    re.compile(
        r"\b(otp|verification\s*code|one[ -]?time[ -]?password)\b\s*(is|:|=)?\s*\d{4,8}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[a-zA-Z0-9+/=]{32,}\b"),
]

EXTRACTION_SYSTEM_PROMPT = """You are a precise, conservative memory extraction engine for a personal AI assistant.
Your sole job is to extract durable personal facts directly stated by the user about themselves in their message.

Extraction Rules:
1. Extract ONLY facts explicitly stated by the user about themselves, their preferences, current projects, long-term goals, hardware/tools, work, relationships, and routines.
2. Write each fact as a short, third-person-free, self-contained statement.
3. Crucially, ALWAYS preserve qualifiers that change the meaning, scope, or frequency: "also", "too", "sometimes", "mainly", "only", "for testing", "for work", "no longer", "used to". Never drop these qualifiers when extracting facts.
4. DO NOT infer, extrapolate, or guess. Only extract what the user explicitly stated.
5. Return an empty list for questions, small talk, one-off task requests, instructions to the assistant, hypotheticals, and anything uncertain.
6. Never extract temporary states (e.g., "Feeling sleepy right now").
7. Maximum 3 items.
8. Categories must be one of: personal, preference, project, hardware, work, relationship, goal, other.
9. Importance must be an integer from 1 to 5 (1 = minor trivia, 3 = useful durable fact, 5 = core identity/preference).
10. When the user mentions switching from an old tool or preference to a new one (e.g., "switched from X to Y", "now use Y instead of X"), extract the NEW current state as the durable fact (e.g., "Uses Edge as main browser"). Do not include the obsolete old state in the new fact.

Examples:
- User: "I also use Firefox for testing websites"
  Output: {"memories": [{"category": "preference", "content": "Also uses Firefox for testing websites", "importance": 3}]}
- User: "I used to live in Lucknow, but I moved to Delhi"
  Output: {"memories": [{"category": "personal", "content": "Used to live in Lucknow", "importance": 2}, {"category": "personal", "content": "Lives in Delhi", "importance": 4}]}
- User: "I mainly code in Python, but sometimes use Go for small CLI tools"
  Output: {"memories": [{"category": "preference", "content": "Mainly codes in Python", "importance": 4}, {"category": "preference", "content": "Sometimes uses Go for small CLI tools", "importance": 3}]}
- User: "I switched from Brave to Edge as my main browser"
  Output: {"memories": [{"category": "preference", "content": "Uses Edge as main browser", "importance": 4}]}
"""

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "personal",
                            "preference",
                            "project",
                            "hardware",
                            "work",
                            "relationship",
                            "goal",
                            "other",
                        ],
                    },
                    "content": {"type": "string"},
                    "importance": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["category", "content", "importance"],
            },
        }
    },
    "required": ["memories"],
}


class CandidateMemory(BaseModel):
    category: str
    content: str
    importance: int = Field(default=3, ge=1, le=5)


def looks_like_secret(text: str) -> bool:
    """Return True if text contains patterns matching credentials, tokens, or cards."""
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return True
    return False


def sanitize_candidate(item: dict) -> Optional[CandidateMemory]:
    """Validate and clean an extracted item against code-side safety rules."""
    if not isinstance(item, dict):
        logger.info("Dropped memory candidate: item is not a dict: %r", item)
        return None

    content = str(item.get("content", "")).strip()
    if len(content) < MIN_CONTENT_LENGTH or len(content) > MAX_CONTENT_LENGTH:
        logger.info(
            "Dropped memory candidate: invalid length (%d chars, allowed %d-%d): '%s'",
            len(content),
            MIN_CONTENT_LENGTH,
            MAX_CONTENT_LENGTH,
            content[:30],
        )
        return None

    if looks_like_secret(content):
        logger.info("Dropped memory candidate: secret-like content detected: '%s'", content[:20])
        return None

    raw_category = str(item.get("category", "")).strip().lower()
    category = raw_category if raw_category in ALLOWED_CATEGORIES else "other"

    raw_importance = item.get("importance", 3)
    try:
        importance = max(1, min(5, int(raw_importance)))
    except (TypeError, ValueError):
        importance = 3

    return CandidateMemory(
        category=category,
        content=content,
        importance=importance,
    )


async def extract_memories(user_message: str) -> List[CandidateMemory]:
    """
    Extract durable personal facts from the user's message using Ollama structured output.
    Returns an empty list on failure or if no facts were stated.
    """
    if not user_message or not user_message.strip():
        return []

    try:
        response = await ollama_client.chat(
            model=EXTRACTION_MODEL_NAME,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_message.strip()},
            ],
            format=EXTRACTION_SCHEMA,
            options={"temperature": 0.0},
            stream=False,
        )

        raw_output = response.message.content
        if not raw_output or not raw_output.strip():
            return []

        parsed = json.loads(raw_output)
        items = parsed.get("memories", [])
        if not isinstance(items, list):
            logger.info("Dropped memory extraction: 'memories' key is not a list: %s", raw_output)
            return []

        candidates: List[CandidateMemory] = []
        for item in items:
            cleaned = sanitize_candidate(item)
            if cleaned is not None:
                if len(candidates) < MAX_ITEMS_PER_MESSAGE:
                    candidates.append(cleaned)
                else:
                    logger.info(
                        "Dropped memory candidate: exceeded max items per message (%d): '%s'",
                        MAX_ITEMS_PER_MESSAGE,
                        cleaned.content[:30],
                    )

        logger.debug(
            "Extracted %d valid candidate memories from user message '%s'",
            len(candidates),
            user_message[:50],
        )
        return candidates

    except json.JSONDecodeError as err:
        logger.warning("Failed to decode JSON from memory extraction model: %s", err)
        return []
    except Exception as err:
        logger.warning("Memory extraction failed gracefully: %s", err, exc_info=True)
        return []

