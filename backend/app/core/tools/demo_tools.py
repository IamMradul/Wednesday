import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from backend.app.core.tools.registry import Tool, registry

# Base project directory is 4 levels up: backend/app/core/tools -> backend/app/core -> backend/app -> backend -> root
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SANDBOX_DIR = PROJECT_ROOT / "data" / "notes"
MAX_NOTE_SIZE_BYTES = 1_000_000  # 1 MB

SAFE_FILENAME_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\. ]+$")
WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def get_sandbox_dir() -> Path:
    """Return the resolved sandbox directory, ensuring it exists."""
    sandbox_dir = Path(os.getenv("NOTES_SANDBOX_DIR", str(DEFAULT_SANDBOX_DIR))).resolve()
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    return sandbox_dir


def validate_safe_filename(filename: str) -> str:
    """
    Validate that a filename is strictly a safe, single filename without traversal or reserved names.
    This validation runs in the Pydantic schema validation step BEFORE permissions.decide().
    """
    if not isinstance(filename, str):
        raise ValueError("Filename must be a string.")

    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty or whitespace.")

    if len(filename) > 100:
        raise ValueError(f"Invalid filename: length {len(filename)} exceeds maximum allowed of 100 characters.")

    if "\x00" in filename:
        raise ValueError("Invalid filename: null bytes are not permitted.")

    # Reject path separators (POSIX or Windows)
    if "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid filename '{filename}': directory separators ('/' or '\\') are not permitted.")

    # Reject path traversal sequence
    if ".." in filename:
        raise ValueError(f"Invalid filename '{filename}': path traversal sequence '..' is not permitted.")

    # Reject colon (drive letters, alternate data streams e.g. file.txt:stream)
    if ":" in filename:
        raise ValueError(f"Invalid filename '{filename}': colon (drive letter or alternate data stream) is not permitted.")

    # Reject leading or trailing whitespace
    if filename.startswith(" ") or filename.endswith(" "):
        raise ValueError(f"Invalid filename '{filename}': leading or trailing spaces are not permitted.")

    # Reject leading or trailing dots
    if filename.startswith(".") or filename.endswith("."):
        raise ValueError(f"Invalid filename '{filename}': leading or trailing dots are not permitted.")

    if filename in (".", ".."):
        raise ValueError(f"Invalid filename '{filename}': reserved name.")

    if not SAFE_FILENAME_PATTERN.match(filename):
        raise ValueError(f"Invalid filename '{filename}': characters must be alphanumeric, hyphen, underscore, dot, or internal space.")

    # Check Windows reserved device names (check stem, ignoring extension)
    stem = Path(filename).stem.upper()
    if stem in WINDOWS_RESERVED_NAMES or filename.upper() in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid filename '{filename}': reserved device name '{stem}'.")

    return filename


def validate_sandbox_path(filename: str) -> Path:
    """
    Defence-in-depth handler-level check ensuring the path strictly resides within the sandbox directory.
    """
    safe_name = validate_safe_filename(filename)
    sandbox_dir = get_sandbox_dir()
    target_path = (sandbox_dir / safe_name).resolve()

    # Must be strictly within the sandbox directory
    try:
        target_path.relative_to(sandbox_dir)
    except ValueError:
        raise ValueError(f"Path traversal detected: '{filename}' escapes sandbox.")

    # Must be directly in sandbox root (no nested directories)
    if target_path.parent != sandbox_dir:
        raise ValueError(f"Path traversal detected: '{filename}' not in sandbox root.")

    # If the file exists and is a symlink, verify its real target does not escape
    if target_path.is_symlink():
        real_target = target_path.resolve()
        try:
            real_target.relative_to(sandbox_dir)
        except ValueError:
            raise ValueError(f"Symlink traversal detected: '{filename}' points outside sandbox.")

    return target_path


# --- 1. get_current_time ---
class EmptyArgs(BaseModel):
    pass


async def handle_get_current_time(args: EmptyArgs) -> Dict[str, str]:
    now_utc = datetime.now(timezone.utc)
    return {
        "utc": now_utc.isoformat(),
        "local": datetime.now().isoformat(),
    }


# --- 2. list_notes ---
class ListNotesArgs(BaseModel):
    pass


async def handle_list_notes(args: ListNotesArgs) -> Dict[str, Any]:
    sandbox_dir = get_sandbox_dir()
    notes: List[Dict[str, Any]] = []
    for item in sandbox_dir.iterdir():
        if item.is_file() and not item.name.startswith("."):
            notes.append({
                "filename": item.name,
                "size_bytes": item.stat().st_size,
                "modified_at": datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc).isoformat(),
            })
    return {
        "count": len(notes),
        "notes": sorted(notes, key=lambda x: x["filename"]),
    }


# --- 3. create_note ---
class CreateNoteArgs(BaseModel):
    filename: str = Field(..., description="Name of note file")
    content: str = Field(..., max_length=100_000, description="Text content for note")

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        return validate_safe_filename(v)


async def handle_create_note(args: CreateNoteArgs) -> Dict[str, Any]:
    target_path = validate_sandbox_path(args.filename)
    encoded = args.content.encode("utf-8")
    if len(encoded) > MAX_NOTE_SIZE_BYTES:
        raise ValueError(f"Content exceeds size limit of {MAX_NOTE_SIZE_BYTES} bytes.")

    target_path.write_text(args.content, encoding="utf-8")
    return {
        "status": "created",
        "filename": target_path.name,
        "bytes_written": len(encoded),
    }


# --- 4. delete_note ---
class DeleteNoteArgs(BaseModel):
    filename: str = Field(..., description="Name of note file to delete")

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        return validate_safe_filename(v)


async def handle_delete_note(args: DeleteNoteArgs) -> Dict[str, Any]:
    target_path = validate_sandbox_path(args.filename)
    if not target_path.exists() or not target_path.is_file():
        raise FileNotFoundError(f"Note '{args.filename}' not found.")

    target_path.unlink()
    return {
        "status": "deleted",
        "filename": target_path.name,
    }


def register_demo_tools() -> None:
    """Register the 4 standard demo tools into the global registry."""
    if not registry.get("get_current_time"):
        registry.register(Tool(
            name="get_current_time",
            description=(
                "Return the current date and time (both UTC and local timezone). "
                "Must be used for ANY question about today's date, the day of the week, or the current time."
            ),
            args_model=EmptyArgs,
            handler=handle_get_current_time,
            risk_tier="low",
        ))

    if not registry.get("list_notes"):
        registry.register(Tool(
            name="list_notes",
            description="List existing note files in the notes sandbox.",
            args_model=ListNotesArgs,
            handler=handle_list_notes,
            risk_tier="low",
        ))

    if not registry.get("create_note"):
        registry.register(Tool(
            name="create_note",
            description="Create or overwrite a text note in the notes sandbox.",
            args_model=CreateNoteArgs,
            handler=handle_create_note,
            risk_tier="medium",
        ))

    if not registry.get("delete_note"):
        registry.register(Tool(
            name="delete_note",
            description="Permanently delete a text note from the notes sandbox.",
            args_model=DeleteNoteArgs,
            handler=handle_delete_note,
            risk_tier="high",
            flags={"irreversible"},
        ))

