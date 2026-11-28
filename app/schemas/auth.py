from typing import Optional
from pydantic import BaseModel, EmailStr
from schemas.user import UserResponse


class UserRegister(BaseModel):
    name: str
    email: EmailStr
    mobile: str
    password: str
    role: Optional[str] = "agent_user"
    tenant_id: Optional[str] = None


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse
    expires_in: int


class RegisterResponse(BaseModel):
    message: str
    user_id: str
