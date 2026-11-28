from enum import Enum
from typing import Optional
from datetime import datetime
from pydantic import BaseModel, EmailStr


class UserRole(str, Enum):
    admin = "admin"
    tenant_admin = "tenant_admin"
    agent_user = "agent_user"


class UserCreate(BaseModel):
    name: Optional[str] = None
    email: EmailStr
    mobile: Optional[str] = None
    password: str
    role: UserRole = UserRole.agent_user
    tenant_id: Optional[str] = None
    is_active: bool = True
    last_login: Optional[datetime] = None


class UserUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[EmailStr] = None
    mobile: Optional[str] = None
    password: Optional[str] = None
    role: Optional[UserRole] = None
    tenant_id: Optional[str] = None
    is_active: Optional[bool] = None
    last_login: Optional[datetime] = None


class UserResponse(BaseModel):
    id: str
    name: str
    email: str
    mobile: str
    role: UserRole
    tenant_id: Optional[str] = None
    is_active: bool
    last_login: Optional[datetime] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class UserLogin(BaseModel):
    email: EmailStr
    password: str
