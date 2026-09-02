from fastapi import APIRouter
from .auth import router as auth_router
from .keys import router as keys_router
from .models import router as models_router

admin_router = APIRouter(prefix="/admin", tags=["Admin Dashboard"])
admin_router.include_router(auth_router)
admin_router.include_router(keys_router)
admin_router.include_router(models_router)
