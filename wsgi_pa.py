"""
WSGI adapter untuk menjalankan FastAPI (src.api:app) di PythonAnywhere Free Tier
menggunakan a2wsgi.
"""

from a2wsgi import ASGIMiddleware
from src.api import app

application = ASGIMiddleware(app)
