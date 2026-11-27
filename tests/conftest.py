import pytest
from backend.app.core.database import engine


@pytest.fixture(autouse=True)
async def cleanup_db_connections():
    """Ensure connection pool is disposed after each async test so closed event loops don't cause errors."""
    yield
    try:
        await engine.dispose()
    except Exception:
        pass

