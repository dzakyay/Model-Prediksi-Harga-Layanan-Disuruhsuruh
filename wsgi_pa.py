from a2wsgi import ASGIMiddleware
from src.api import app

application = ASGIMiddleware(app)
