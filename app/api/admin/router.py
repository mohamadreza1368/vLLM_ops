from fastapi import APIRouter
from .auth import router as auth_router
from .dashboard import router as dashboard_router
from .keys import router as keys_router
from .logs import router as logs_router
from .models import router as models_router
from .admins import router as admins_router

admin_router = APIRouter(prefix="/admin", tags=["Admin Dashboard"])
admin_router.include_router(auth_router)
admin_router.include_router(dashboard_router)
admin_router.include_router(keys_router)
admin_router.include_router(models_router)
admin_router.include_router(logs_router)
admin_router.include_router(admins_router)
