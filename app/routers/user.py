from typing import List, Optional
from fastapi import APIRouter, HTTPException
from schemas.user import (
    UserCreate,
    UserLogin,
    UserResponse,
    UserRole,
    UserUpdate,
)
from utils.db import user as user_db

router = APIRouter(prefix="/user", tags=["user"])


@router.post("/create", response_model=UserResponse, status_code=201)
async def create_user(user: UserCreate):
    """Create a new user"""
    return await user_db.create_user(user)


@router.get("/list/{user_id}", response_model=UserResponse)
async def read_user(user_id: str):
    """Get user by ID"""
    return await user_db.get_user_by_id(user_id)


@router.get("/list", response_model=List[UserResponse])
async def read_all_users(tenant_id: Optional[str] = None):
    """Get all users, optionally filtered by tenant_id"""
    return await user_db.get_all_users(tenant_id)


@router.put("/update/{user_id}", response_model=UserResponse)
async def update_user(user_id: str, user_update: UserUpdate):
    """Update user by ID"""
    return await user_db.update_user(user_id, user_update)


@router.delete("/delete/{user_id}", status_code=204)
async def delete_user(user_id: str):
    """Delete user by ID"""
    await user_db.delete_user(user_id)
    return None


@router.post("/login")
async def login_user(credentials: UserLogin):
    """Login user and return user info"""
    user_data = await user_db.get_user_by_email(credentials.email)
    
    if not user_data:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    
    if not user_db.verify_password(credentials.password, user_data["password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    await user_db.update_last_login(user_data["id"])
    refreshed_user = await user_db.get_user_by_id(user_data["id"])
    
    return {
        "message": "Login successful",
        "user": UserResponse(
            id=refreshed_user.id,
            name=refreshed_user.name,
            email=refreshed_user.email,
            mobile=refreshed_user.mobile,
            role=UserRole(refreshed_user.role.value),
            tenant_id=refreshed_user.tenant_id,
            is_active=refreshed_user.is_active,
            last_login=refreshed_user.last_login,
            created_at=refreshed_user.created_at,
            updated_at=refreshed_user.updated_at,
        )
    }

