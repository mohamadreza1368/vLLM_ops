from typing import List, Optional
from pydantic import BaseModel, Field


class CreateKeyForm(BaseModel):
    user_name: str = Field(min_length=1, max_length=100)
    rpm_limit: int = Field(default=60, ge=1, le=10000)
    expires_at: Optional[str] = None
    total_tokens_limit: int = Field(default=0, ge=0)
    daily_tokens_limit: int = Field(default=0, ge=0)
    priority: int = Field(default=2, ge=1, le=2)


class UpdateRateLimitForm(BaseModel):
    rpm_limit: int = Field(ge=1, le=10000)


class UpdatePriorityForm(BaseModel):
    priority: int = Field(ge=1, le=2)


class UpdateQuotaForm(BaseModel):
    expires_at: Optional[str] = None
    total_tokens_limit: int = Field(default=0, ge=0)
    daily_tokens_limit: int = Field(default=0, ge=0)


class AssignModelsForm(BaseModel):
    model_ids: List[int] = Field(default_factory=list)


class LoginForm(BaseModel):
    username: str
    password: str
