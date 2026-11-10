
from ollama import AsyncClient

# Keep Ollama accessible only on this computer.
ollama_client = AsyncClient(
    host="http://127.0.0.1:11434"
)

MODEL_NAME = "wednesday"
