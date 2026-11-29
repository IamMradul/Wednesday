import logging
import mimetypes
import os
import re
import stat
import urllib.parse
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

# Ensure standard RFC-compliant MIME types regardless of Windows Registry quirks
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

from backend.app.api.chat import router as chat_router
from backend.app.api.conversations import router as conversations_router
from backend.app.api.memories import router as memories_router
from backend.app.api.tools import router as tools_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

UI_CSP = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)


def get_allowed_hosts() -> List[str]:
    """Read ALLOWED_HOSTS from environment (default: 127.0.0.1,localhost)."""
    raw = os.getenv("ALLOWED_HOSTS", "127.0.0.1,localhost")
    hosts = [h.strip() for h in raw.split(",") if h.strip()]
    return hosts or ["127.0.0.1", "localhost"]


class DynamicTrustedHostMiddleware:
    """
    DNS-rebinding protection delegating to Starlette TrustedHostMiddleware
    with ALLOWED_HOSTS evaluated dynamically from environment.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        delegate = TrustedHostMiddleware(
            self.app,
            allowed_hosts=get_allowed_hosts(),
            www_redirect=False,
        )
        await delegate(scope, receive, send)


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


class SafeStaticFiles(StaticFiles):
    """StaticFiles mount blocking dotfiles, dot-dirs, backslashes, null bytes, traversal, and symlink/junction escapes."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        raw_path = scope.get("raw_path", b"").decode("latin-1", errors="replace")
        decoded_raw = urllib.parse.unquote(raw_path)
        scope_path = scope.get("path", "")

        # Inspect URL paths before OS separator normalization (blocks .., %2e%2e, \, %5c, null bytes, dotfiles at any depth)
        for url_candidate in (raw_path, decoded_raw, scope_path, urllib.parse.unquote(scope_path)):
            if "\\" in url_candidate or "\x00" in url_candidate or ":" in url_candidate:
                raise HTTPException(status_code=404, detail="Not found")
            segments = [seg for seg in url_candidate.split("/") if seg]
            for seg in segments:
                if seg in (".", "..") or seg.startswith("."):
                    raise HTTPException(status_code=404, detail="Not found")

        base_dir = Path(os.path.realpath(str(self.directory)))
        base_real = str(base_dir)

        # Starlette joins segments with os.sep ('\\' on Windows), so split on '/' and '\\' rather than banning os.sep
        if path not in ("", "."):
            if "\x00" in path or ":" in path:
                raise HTTPException(status_code=404, detail="Not found")
            parts = [p for p in re.split(r"[\\/]", path) if p]
            current = base_dir
            for part in parts:
                if part in (".", "..") or part.startswith("."):
                    raise HTTPException(status_code=404, detail="Not found")
                current = current / part
                if _is_reparse_or_symlink(current):
                    raise HTTPException(status_code=404, detail="Not found")

            target_real = os.path.realpath(str(current))
            try:
                common = os.path.commonpath([base_real, target_real])
            except ValueError as exc:
                raise HTTPException(status_code=404, detail="Not found") from exc
            if os.path.normcase(common) != os.path.normcase(base_real):
                raise HTTPException(status_code=404, detail="Not found")

        response = await super().get_response(path, scope)
        if response.status_code == 200:
            lower_path = path.lower()
            if lower_path.endswith(".js"):
                response.headers["content-type"] = "text/javascript; charset=utf-8"
            elif lower_path.endswith(".css"):
                response.headers["content-type"] = "text/css; charset=utf-8"
        return response


app = FastAPI(
    title="Wednesday AI Assistant",
    description="Local-first personal AI assistant",
    version="0.1.0",
)

app.add_middleware(DynamicTrustedHostMiddleware)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"

    req_path = request.url.path
    if req_path == "/ui" or req_path.startswith("/ui/") or req_path == "/":
        response.headers["Content-Security-Policy"] = UI_CSP
    else:
        response.headers["Cache-Control"] = "no-store"

    return response


@app.get("/")
async def root_redirect():
    return RedirectResponse(url="/ui/", status_code=307)


@app.get("/health")
async def health():
    return {
        "status": "online",
        "assistant": "Wednesday",
    }


app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(memories_router)
app.include_router(tools_router)

app.mount("/ui", SafeStaticFiles(directory=str(FRONTEND_DIR), html=True), name="ui")
