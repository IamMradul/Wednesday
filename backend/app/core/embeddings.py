import logging
from typing import List
from ollama import ResponseError

from backend.app.core.llm import ollama_client

logger = logging.getLogger(__name__)

EMBED_MODEL_NAME = "nomic-embed-text"
EMBED_DIMENSION = 768
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


async def embed_text(text: str) -> List[float]:
    """
    Generate an embedding vector for the provided text using Ollama.
    Tries ollama_client.embed() first, falling back to ollama_client.embeddings().
    """
    if not text:
        raise ValueError("Text to embed cannot be empty")

    try:
        if hasattr(ollama_client, "embed"):
            try:
                response = await ollama_client.embed(
                    model=EMBED_MODEL_NAME,
                    input=text,
                )
                embeddings = getattr(response, "embeddings", None)
                if embeddings is None and isinstance(response, dict):
                    embeddings = response.get("embeddings")

                if embeddings and len(embeddings) > 0:
                    return list(embeddings[0])
            except (AttributeError, TypeError) as fallback_err:
                logger.debug(
                    "ollama_client.embed failed with %s; falling back to embeddings()",
                    fallback_err,
                )

        # Fallback to embeddings()
        response = await ollama_client.embeddings(
            model=EMBED_MODEL_NAME,
            prompt=text,
        )
        embedding = getattr(response, "embedding", None)
        if embedding is None and isinstance(response, dict):
            embedding = response.get("embedding")

        if embedding is not None:
            return list(embedding)

        raise RuntimeError(
            f"Unexpected empty embedding response from Ollama for model '{EMBED_MODEL_NAME}'"
        )

    except ResponseError as e:
        if getattr(e, "status_code", None) == 404 or "not found" in str(e).lower():
            logger.error(
                "Embedding model '%s' not found in Ollama. Run `ollama pull %s`.",
                EMBED_MODEL_NAME,
                EMBED_MODEL_NAME,
            )
            raise RuntimeError(
                f"Embedding model '{EMBED_MODEL_NAME}' not found. Run `ollama pull {EMBED_MODEL_NAME}`."
            ) from e
        raise RuntimeError(f"Ollama embedding request failed: {e}") from e
    except Exception as e:
        logger.error("Failed to generate embedding: %s", e)
        raise RuntimeError(f"Failed to generate embedding: {e}") from e


async def embed_document(text: str) -> List[float]:
    """
    Embed text intended for storage as a document/memory (prefixed with search_document:).
    """
    return await embed_text(f"{DOCUMENT_PREFIX}{text}")


async def embed_query(query: str) -> List[float]:
    """
    Embed text intended for searching/retrieving memories (prefixed with search_query:).
    """
    return await embed_text(f"{QUERY_PREFIX}{query}")

