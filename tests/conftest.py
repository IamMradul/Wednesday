import pytest
from backend.app.core.database import engine
from backend.app.main import app


@pytest.fixture(autouse=True)
async def cleanup_db_connections():
    """Ensure connection pool and dependency overrides are cleaned up after each async test."""
    yield
    app.dependency_overrides.clear()
    try:
        await engine.dispose()
    except Exception:
        pass

