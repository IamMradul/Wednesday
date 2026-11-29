import os
import platform
import re
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from pydantic import BaseModel, Field, field_validator

from backend.app.core.tools.registry import Tool, registry

# Base project directory: backend/app/core/tools -> backend/app/core -> backend/app -> backend -> root
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_WORKSPACE_REL = "data/workspace"

MAX_WORKSPACE_PATH_CHARS = 200
MAX_WORKSPACE_PATH_COMPONENTS = 8
MAX_READ_FILE_BYTES = 1_000_000  # 1 MB
DEFAULT_READ_MAX_CHARS = 4000
HARD_READ_MAX_CHARS = 8000
BINARY_SNIFF_BYTES = 4096

MAX_SEARCH_RESULTS = 20
MAX_SNIPPET_CHARS = 120
MAX_FILES_VISITED = 2000
MAX_SCAN_SECONDS = 5.0

ALLOWED_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".log",
    ".py",
    ".yaml",
    ".yml",
    ".toml",
}

WORKSPACE_PATH_PATTERN = re.compile(r"^[A-Za-z0-9 ._/-]+$")

WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def get_workspace_dir() -> Path:
    """Resolve WORKSPACE_DIR (default 'data/workspace' relative to project root) and create if missing."""
    raw = os.getenv("WORKSPACE_DIR", DEFAULT_WORKSPACE_REL)
    raw_path = Path(raw)
    if not raw_path.is_absolute():
        raw_path = PROJECT_ROOT / raw_path
    raw_path.mkdir(parents=True, exist_ok=True)
    return Path(os.path.realpath(str(raw_path)))


def _is_reparse_or_symlink(path: Path) -> bool:
    """Return True if path is a symlink or a Windows reparse point / junction."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        file_attrs = getattr(st, "st_file_attributes", 0)
        if file_attrs & reparse_attr:
            return True
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def _strip_control_chars(text: str, allow_newlines_tabs: bool = True) -> str:
    """Strip ASCII/Unicode C0/DEL control characters cleanly."""
    if allow_newlines_tabs:
        normalized = text.replace("\r\n", "\n").replace("\r", "")
        return "".join(
            ch for ch in normalized
            if ch in ("\n", "\t") or (ord(ch) >= 32 and ord(ch) != 127)
        )
    collapsed = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = "".join(ch for ch in collapsed if ord(ch) >= 32 and ord(ch) != 127)
    return re.sub(r" {2,}", " ", cleaned).strip()


def validate_workspace_relative_path(relative_path: str, allow_empty: bool = False) -> List[str]:
    """
    Validate a relative workspace input path before OS normalization.
    Returns validated path components (empty list if allow_empty and relative_path == '').
    """
    if not isinstance(relative_path, str):
        raise ValueError("Path must be a string.")

    if relative_path == "":
        if allow_empty:
            return []
        raise ValueError("Path cannot be empty.")

    if "\x00" in relative_path:
        raise ValueError("Invalid path: null bytes are not permitted.")

    if len(relative_path) > MAX_WORKSPACE_PATH_CHARS:
        raise ValueError(
            f"Invalid path: length {len(relative_path)} exceeds maximum allowed of {MAX_WORKSPACE_PATH_CHARS} characters."
        )

    if "\\" in relative_path:
        raise ValueError("Invalid path: backslashes '\\' are not permitted; use '/' as separator.")

    if ":" in relative_path:
        raise ValueError("Invalid path: colons ':' (drive letters or alternate data streams) are not permitted.")

    if relative_path.startswith("/"):
        raise ValueError("Invalid path: absolute paths starting with '/' are not permitted.")

    if relative_path.endswith("/"):
        raise ValueError("Invalid path: trailing '/' is not permitted.")

    if ".." in relative_path:
        raise ValueError("Invalid path: traversal sequence '..' is not permitted.")

    if not relative_path.isascii() or not WORKSPACE_PATH_PATTERN.match(relative_path):
        raise ValueError(
            "Invalid path: only ASCII [A-Za-z0-9 ._-] characters and '/' separators are permitted."
        )

    parts = relative_path.split("/")
    if len(parts) > MAX_WORKSPACE_PATH_COMPONENTS:
        raise ValueError(
            f"Invalid path: {len(parts)} components exceeds maximum allowed of {MAX_WORKSPACE_PATH_COMPONENTS}."
        )

    for part in parts:
        if not part or not part.strip():
            raise ValueError("Invalid path: empty or whitespace-only component is not permitted.")
        if part in (".", ".."):
            raise ValueError(f"Invalid path: reserved component '{part}' is not permitted.")
        if part.startswith(" ") or part.endswith(" "):
            raise ValueError(f"Invalid path component '{part}': leading or trailing spaces are not permitted.")
        if part.startswith(".") or part.endswith("."):
            raise ValueError(f"Invalid path component '{part}': leading or trailing dots are not permitted.")

        stem = part.split(".")[0].upper()
        if stem in WINDOWS_RESERVED_NAMES or part.upper() in WINDOWS_RESERVED_NAMES:
            raise ValueError(f"Invalid path component '{part}': Windows reserved device name '{stem}'.")

    return parts


def resolve_in_workspace(relative_path: str, allow_empty: bool = False) -> Path:
    """
    Validate and resolve a relative path strictly inside WORKSPACE_DIR.
    Rejects traversal, absolute paths, drive letters, ADS, reserved names, trailing dots/spaces,
    non-ASCII characters, symlinks/junctions/reparse points, and commonpath escapes.
    """
    parts = validate_workspace_relative_path(relative_path, allow_empty=allow_empty)

    workspace_root = get_workspace_dir()
    workspace_real = os.path.realpath(str(workspace_root))

    if _is_reparse_or_symlink(workspace_root):
        raise ValueError("Workspace root cannot be a symlink or reparse point.")

    if not parts:
        return Path(workspace_real)

    # Check every intermediate component for symlinks / junctions / reparse points before resolving
    current = Path(workspace_real)
    for part in parts:
        current = current / part
        if _is_reparse_or_symlink(current):
            raise ValueError(f"Symlinks and reparse points are not permitted inside workspace ('{part}').")

    normalized_rel = os.path.join(*parts)
    candidate = os.path.join(workspace_real, normalized_rel)
    target_real = os.path.realpath(candidate)

    try:
        common = os.path.commonpath([workspace_real, target_real])
    except ValueError as exc:
        raise ValueError(f"Path '{relative_path}' resolves outside workspace.") from exc

    if os.path.normcase(common) != os.path.normcase(workspace_real):
        raise ValueError(f"Path '{relative_path}' escapes workspace root.")

    return Path(target_real)


# --- 1. get_system_info ---
class SystemInfoArgs(BaseModel):
    pass


async def handle_get_system_info(args: SystemInfoArgs) -> Dict[str, Any]:
    """Return non-identifying hardware, OS, memory, disk, and battery status."""
    vm = psutil.virtual_memory()
    sys_drive = (os.getenv("SystemDrive", "C:") + os.sep) if os.name == "nt" else "/"
    disk = psutil.disk_usage(sys_drive)
    battery = psutil.sensors_battery()

    battery_info: Optional[Dict[str, Any]]
    if battery is not None:
        battery_info = {
            "percent": round(float(battery.percent), 1),
            "power_plugged": bool(battery.power_plugged),
        }
    else:
        battery_info = None

    return {
        "os": {
            "name": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": {
            "model": platform.processor() or platform.machine(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
        },
        "ram": {
            "total_bytes": int(vm.total),
            "available_bytes": int(vm.available),
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "percent_used": float(vm.percent),
        },
        "disk": {
            "total_bytes": int(disk.total),
            "free_bytes": int(disk.free),
            "total_gb": round(disk.total / (1024 ** 3), 2),
            "free_gb": round(disk.free / (1024 ** 3), 2),
            "percent_used": float(disk.percent),
        },
        "battery": battery_info,
    }


# --- 2. search_files ---
class SearchFilesArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=200, description="Case-insensitive substring to search")
    path: str = Field(default="", description="Optional relative folder path inside workspace")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Search query cannot be empty or whitespace.")
        return v

    @field_validator("path")
    @classmethod
    def validate_path(cls, v: str) -> str:
        resolve_in_workspace(v, allow_empty=True)
        return v


def _extract_snippet(text: str, match_idx: int, query_len: int) -> str:
    """Extract a clean single-line snippet <= MAX_SNIPPET_CHARS around match_idx."""
    half = max(0, (MAX_SNIPPET_CHARS - query_len) // 2)
    start = max(0, match_idx - half)
    end = min(len(text), start + MAX_SNIPPET_CHARS)
    raw = text[start:end]
    cleaned = _strip_control_chars(raw, allow_newlines_tabs=False)
    if len(cleaned) > MAX_SNIPPET_CHARS:
        return cleaned[:MAX_SNIPPET_CHARS]
    return cleaned


async def handle_search_files(args: SearchFilesArgs) -> Dict[str, Any]:
    """Search file names and allowed text file contents under workspace (read-only)."""
    workspace_dir = get_workspace_dir()
    search_root = resolve_in_workspace(args.path, allow_empty=True)

    if not search_root.exists():
        raise FileNotFoundError(f"Workspace path '{args.path or '.'}' does not exist.")
    if not search_root.is_dir():
        raise ValueError(f"Workspace path '{args.path}' is not a directory.")

    query_lower = args.query.lower()
    results: List[Dict[str, Any]] = []
    files_visited = 0
    scan_truncated = False
    start_time = time.monotonic()

    for root, dirs, files in os.walk(search_root, followlinks=False):
        if (time.monotonic() - start_time) >= MAX_SCAN_SECONDS:
            scan_truncated = True
            break

        # Prune reparse points / symlinks / junctions from directory traversal
        safe_dirs = []
        root_path = Path(root)
        for d in sorted(dirs):
            if not _is_reparse_or_symlink(root_path / d):
                safe_dirs.append(d)
        dirs[:] = safe_dirs

        for fname in sorted(files):
            if len(results) >= MAX_SEARCH_RESULTS:
                scan_truncated = True
                break
            if files_visited >= MAX_FILES_VISITED or (time.monotonic() - start_time) >= MAX_SCAN_SECONDS:
                scan_truncated = True
                break

            files_visited += 1
            file_path = root_path / fname
            if _is_reparse_or_symlink(file_path):
                continue

            try:
                st = file_path.stat()
            except OSError:
                continue

            rel_path = file_path.relative_to(workspace_dir).as_posix()
            name_matched = query_lower in rel_path.lower()
            content_matched = False
            snippet: Optional[str] = None

            if (
                file_path.suffix.lower() in ALLOWED_TEXT_EXTENSIONS
                and st.st_size <= MAX_READ_FILE_BYTES
            ):
                try:
                    with open(file_path, "rb") as f:
                        raw = f.read(MAX_READ_FILE_BYTES + 1)
                    if len(raw) <= MAX_READ_FILE_BYTES and b"\x00" not in raw[:BINARY_SNIFF_BYTES]:
                        decoded = raw.decode("utf-8", errors="replace")
                        idx = decoded.lower().find(query_lower)
                        if idx != -1:
                            content_matched = True
                            snippet = _extract_snippet(decoded, idx, len(args.query))
                except OSError:
                    pass

            if name_matched or content_matched:
                entry: Dict[str, Any] = {
                    "path": rel_path,
                    "size_bytes": int(st.st_size),
                    "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    "match_type": "both" if (name_matched and content_matched) else ("name" if name_matched else "content"),
                }
                if snippet is not None:
                    entry["snippet"] = snippet
                results.append(entry)

        if scan_truncated or len(results) >= MAX_SEARCH_RESULTS:
            scan_truncated = True
            break

    return {
        "query": args.query,
        "count": len(results),
        "truncated": scan_truncated,
        "results": results,
    }


# --- 3. read_text_file ---
class ReadTextFileArgs(BaseModel):
    path: str = Field(..., description="Relative path to text file inside workspace")
    max_chars: int = Field(
        default=DEFAULT_READ_MAX_CHARS,
        ge=1,
        description="Maximum characters to return (hard cap 8000)",
    )

    @field_validator("path")
    @classmethod
    def validate_path(cls, v: str) -> str:
        resolve_in_workspace(v, allow_empty=False)
        return v


async def handle_read_text_file(args: ReadTextFileArgs) -> Dict[str, Any]:
    """Read a safe UTF-8 text file inside workspace (read-only)."""
    workspace_dir = get_workspace_dir()
    target_path = resolve_in_workspace(args.path, allow_empty=False)

    if not target_path.exists():
        raise FileNotFoundError(f"File '{args.path}' not found in workspace.")
    if not target_path.is_file():
        raise ValueError(f"Path '{args.path}' is not a regular file.")

    ext = target_path.suffix.lower()
    if ext not in ALLOWED_TEXT_EXTENSIONS:
        raise ValueError(
            f"Extension '{ext or '<none>'}' is not permitted. Allowed extensions: {sorted(ALLOWED_TEXT_EXTENSIONS)}."
        )

    st = target_path.stat()
    if st.st_size > MAX_READ_FILE_BYTES:
        raise ValueError(
            f"File '{args.path}' size ({st.st_size} bytes) exceeds 1 MB limit ({MAX_READ_FILE_BYTES} bytes)."
        )

    with open(target_path, "rb") as f:
        raw_bytes = f.read(MAX_READ_FILE_BYTES + 1)

    if len(raw_bytes) > MAX_READ_FILE_BYTES:
        raise ValueError(f"File '{args.path}' exceeds 1 MB limit.")

    if b"\x00" in raw_bytes[:BINARY_SNIFF_BYTES]:
        raise ValueError(f"Refusing binary file '{args.path}': null bytes detected.")

    decoded = raw_bytes.decode("utf-8", errors="replace")
    cleaned = _strip_control_chars(decoded, allow_newlines_tabs=True)

    effective_max = min(args.max_chars, HARD_READ_MAX_CHARS)
    truncated = len(cleaned) > effective_max
    content = cleaned[:effective_max] if truncated else cleaned

    rel_path = target_path.relative_to(workspace_dir).as_posix()
    res: Dict[str, Any] = {
        "path": rel_path,
        "size_bytes": int(st.st_size),
        "truncated": truncated,
        "content": content,
    }
    if truncated:
        res["truncation_note"] = f"Content truncated from {len(cleaned)} to {effective_max} characters."
    return res


def register_read_tools() -> None:
    """Resolve/create workspace at startup and register all read-only tools."""
    get_workspace_dir()

    if not registry.get("get_system_info"):
        registry.register(Tool(
            name="get_system_info",
            description=(
                "Get non-identifying local system status including OS version, CPU cores, "
                "total/available RAM, system disk space, and battery/power state."
            ),
            args_model=SystemInfoArgs,
            handler=handle_get_system_info,
            risk_tier="low",
        ))

    if not registry.get("search_files"):
        registry.register(Tool(
            name="search_files",
            description=(
                "Search file names and UTF-8 text file contents inside the workspace folder "
                "(read-only, case-insensitive substring match)."
            ),
            args_model=SearchFilesArgs,
            handler=handle_search_files,
            risk_tier="low",
        ))

    if not registry.get("read_text_file"):
        registry.register(Tool(
            name="read_text_file",
            description=(
                "Read the text contents of an allowed file (.txt, .md, .csv, .json, .log, .py, "
                ".yaml, .yml, .toml) inside the workspace folder."
            ),
            args_model=ReadTextFileArgs,
            handler=handle_read_text_file,
            risk_tier="low",
        ))
