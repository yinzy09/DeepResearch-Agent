"""Compatibility entrypoint for the FastAPI application.

Run locally with:
    python main.py

ASGI servers can also keep using:
    uvicorn main:app
"""

import os

import uvicorn

from deepresearch.api import app


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", "8000")),
        proxy_headers=True,
    )
