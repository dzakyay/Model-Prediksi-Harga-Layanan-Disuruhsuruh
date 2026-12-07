"""
Entrypoint root untuk menjalankan FastAPI server:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from src.api import app

__all__ = ["app"]
