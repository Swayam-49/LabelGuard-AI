"""FastAPI application entry point for LabelGuard AI.

Registers health and packaging inspection API routers and configures CORS for local
React + Vite development.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_cors_origins

app = FastAPI(
    title="LabelGuard AI",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
