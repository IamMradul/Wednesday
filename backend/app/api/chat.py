
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from backend.app.core.llm import ollama_client, MODEL_NAME

router = APIRouter()

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        result = await ollama_client.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": request.message}
            ],
            stream=False
        )

        return ChatResponse(
            response=result.message.content
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"AI processing failed: {str(error)}"
        )
