import hmac
import os
from typing import Optional
from fastapi import Header, HTTPException, status


def verify_api_token(authorization: Optional[str] = Header(None)) -> str:
    """
    Authenticate requests using Bearer token.
    Fails closed (HTTP 500) if API_TOKEN is unset in the environment.
    Returns 401 if missing, malformed, or invalid token.
    """
    configured_token = os.getenv("API_TOKEN")
    if not configured_token or not configured_token.strip():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server security configuration error: API_TOKEN is not configured. Routes are locked.",
        )

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provided_token = parts[1]
    if not hmac.compare_digest(provided_token, configured_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return provided_token
