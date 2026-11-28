from datetime import datetime, timedelta, timezone
from typing import Optional
import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jwt import InvalidTokenError
from schemas.auth import RegisterResponse, TokenResponse, UserLogin, UserRegister
from schemas.user import UserRole
from utils.db import user as user_db
from config.config import TokenConfig
from schemas.user import UserCreate
from constants.constants import UrlConstants

router = APIRouter(prefix="/auth", tags=["auth"])

# Security settings
SECRET_KEY = TokenConfig.Jwt.SECRET_KEY
ALGORITHM = TokenConfig.Jwt.ALGORITHM
ACCESS_TOKEN_EXPIRE_DAYS = TokenConfig.Jwt.ACCESS_TOKEN_EXPIRE_DAYS

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=UrlConstants.LOGIN_TOKEN_URL)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a signed JWT with expiration."""
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta if expires_delta else timedelta(minutes=15)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(token: str = Depends(oauth2_scheme)):
    """Decode JWT, validate, and return the current user."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: Optional[str] = payload.get("user_id")
        if user_id is None:
            raise credentials_exception
    except InvalidTokenError:
        raise credentials_exception

    user = await user_db.get_user_by_id(user_id)
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "mobile": user.mobile,
        "role": user.role.value,
        "tenant_id": user.tenant_id,
    }


@router.post("/register", response_model=RegisterResponse, status_code=201)
async def register_user(user: UserRegister):
    """Register a new user"""
    # Convert role string to UserRole enum
    role = UserRole(user.role) if user.role else UserRole.agent_user
    
    # Create UserCreate from UserRegister
    user_create = UserCreate(
        name=user.name,
        email=user.email,
        mobile=user.mobile,
        password=user.password,  # In production, hash this password
        role=role,
        tenant_id=user.tenant_id
    )
    
    created_user = await user_db.create_user(user_create)
    
    return RegisterResponse(
        message="User registered successfully",
        user_id=created_user.id
    )


@router.post("/login", response_model=TokenResponse)
async def login(credentials: UserLogin):
    """
    Login user and return access token.
    
    Accepts email and password in JSON request body.
    """
    user_data = await user_db.get_user_by_email(credentials.email)
    
    if not user_data:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Verify hashed password
    if not user_db.verify_password(credentials.password, user_data["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user_data.get("is_active", 1):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    await user_db.update_last_login(user_data["id"])
    refreshed_user = await user_db.get_user_by_id(user_data["id"])
    
    access_token_expires = timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS)
    access_token = create_access_token(
        data={"user_id": user_data["id"]},
        expires_delta=access_token_expires,
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=refreshed_user,
        expires_in=int(access_token_expires.total_seconds()),
    )


@router.post("/token", response_model=TokenResponse)
async def login_token(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    OAuth2-compatible token endpoint for Swagger UI authorization.
    
    Uses form data where 'username' field accepts email addresses.
    This endpoint is used by Swagger UI for OAuth2 authentication flow.
    """
    # OAuth2PasswordRequestForm uses 'username' field, but we accept email addresses
    user_data = await user_db.get_user_by_email(form_data.username)
    
    if not user_data:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Verify hashed password
    if not user_db.verify_password(form_data.password, user_data["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user_data.get("is_active", 1):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    await user_db.update_last_login(user_data["id"])
    refreshed_user = await user_db.get_user_by_id(user_data["id"])
    
    access_token_expires = timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS)
    access_token = create_access_token(
        data={"user_id": user_data["id"]},
        expires_delta=access_token_expires,
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=refreshed_user,
        expires_in=int(access_token_expires.total_seconds()),
    )


@router.post("/logout", dependencies=[Depends(get_current_user)])
async def logout():
    """Logout is a no-op for stateless JWTs; clients should discard tokens."""
    return {"message": "Logged out successfully"}
@router.get("/me", dependencies=[Depends(get_current_user)])
async def read_me(current_user: dict = Depends(get_current_user)):
    return current_user

