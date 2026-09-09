from fastapi import APIRouter
from .chat import router as chat_router
from .models import router as models_router
from .usage import router as usage_router

v1_router = APIRouter(prefix="/v1", tags=["OpenAI v1 Compatible"])
v1_router.include_router(chat_router)
v1_router.include_router(models_router)
v1_router.include_router(usage_router)
