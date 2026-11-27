import logging

from fastapi import FastAPI

from backend.app.api.chat import router as chat_router
from backend.app.api.conversations import router as conversations_router
from backend.app.api.memories import router as memories_router
from backend.app.api.tools import router as tools_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="Wednesday AI Assistant",
    description="Local-first personal AI assistant",
    version="0.1.0"
)


@app.get("/health")
async def health():
    return {
        "status": "online",
        "assistant": "Wednesday"
    }


app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(memories_router)
app.include_router(tools_router)
