import uuid
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import HTTPException
from pwdlib import PasswordHash
from utils.db.db_connection import get_sqlite_connection
from schemas.user import UserCreate, UserUpdate, UserResponse, UserRole


# Use a single hasher instance for hashing and verifying passwords
password_hasher = PasswordHash.recommended()


def _hash_password(password: str) -> str:
    """Return a hashed password."""
    return password_hasher.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against its hash."""
    return password_hasher.verify(plain_password, hashed_password)


async def create_user(user: UserCreate) -> UserResponse:
    """Create a new user"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if email already exists
        await cursor.execute("SELECT id FROM users WHERE email = ?", (user.email,))
        if await cursor.fetchone():
            raise HTTPException(status_code=400, detail="Email already exists")
        
        user_id = str(uuid.uuid4())
        
        await cursor.execute(
            """
            INSERT INTO users (id, name, email, mobile, password, role, tenant_id, is_active, last_login)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                user_id,
                user.name or "",  # Provide empty string default if None (DB requires NOT NULL)
                user.email,
                user.mobile or "",  # Provide empty string default if None (DB requires NOT NULL)
                _hash_password(user.password),
                user.role.value,
                user.tenant_id,
                1 if user.is_active else 0,
                user.last_login.isoformat() if user.last_login else None,
            ),
        )
        
        await conn.commit()
        
        # Return the created user
        return await get_user_by_id(user_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating user: {str(e)}")
    finally:
        await conn.close()


async def get_user_by_id(user_id: str) -> UserResponse:
    """Get user by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        row = await cursor.fetchone()
        
        if not row:
            raise HTTPException(status_code=404, detail="User not found")
        
        return _row_to_user_response(row)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving user: {str(e)}")
    finally:
        await conn.close()


async def get_user_by_email(email: str) -> Optional[dict]:
    """Get user by email (returns dict with password for auth purposes)"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        row = await cursor.fetchone()
        
        if not row:
            return None
        
        return dict(row)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving user: {str(e)}")
    finally:
        await conn.close()


async def get_all_users(tenant_id: Optional[str] = None) -> List[UserResponse]:
    """Get all users, optionally filtered by tenant_id"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        if tenant_id:
            await cursor.execute("SELECT * FROM users WHERE tenant_id = ? ORDER BY created_at DESC", (tenant_id,))
        else:
            await cursor.execute("SELECT * FROM users ORDER BY created_at DESC")
        
        rows = await cursor.fetchall()
        
        return [_row_to_user_response(row) for row in rows]
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving users: {str(e)}")
    finally:
        await conn.close()


async def update_user(user_id: str, user_update: UserUpdate) -> UserResponse:
    """Update user by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if user exists
        await cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        existing = await cursor.fetchone()
        
        if not existing:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Check if email is being updated and already exists
        if user_update.email and user_update.email != existing["email"]:
            await cursor.execute("SELECT id FROM users WHERE email = ? AND id != ?", (user_update.email, user_id))
            if await cursor.fetchone():
                raise HTTPException(status_code=400, detail="Email already exists")
        
        # Build update query dynamically
        update_fields = []
        values = []
        
        if user_update.name is not None:
            update_fields.append("name = ?")
            values.append(user_update.name)
        if user_update.email is not None:
            update_fields.append("email = ?")
            values.append(user_update.email)
        if user_update.mobile is not None:
            update_fields.append("mobile = ?")
            values.append(user_update.mobile)
        if user_update.password is not None:
            update_fields.append("password = ?")
            values.append(_hash_password(user_update.password))
        if user_update.role is not None:
            update_fields.append("role = ?")
            values.append(user_update.role.value)
        if user_update.tenant_id is not None:
            update_fields.append("tenant_id = ?")
            values.append(user_update.tenant_id)
        if user_update.is_active is not None:
            update_fields.append("is_active = ?")
            values.append(1 if user_update.is_active else 0)
        if user_update.last_login is not None:
            update_fields.append("last_login = ?")
            values.append(
                user_update.last_login.isoformat()
                if isinstance(user_update.last_login, datetime)
                else user_update.last_login
            )
        
        if not update_fields:
            # No fields to update, return existing user
            return _row_to_user_response(existing)
        
        update_fields.append("updated_at = CURRENT_TIMESTAMP")
        values.append(user_id)
        
        query = f"UPDATE users SET {', '.join(update_fields)} WHERE id = ?"
        await cursor.execute(query, values)
        
        await conn.commit()
        
        # Return updated user
        return await get_user_by_id(user_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating user: {str(e)}")
    finally:
        await conn.close()


async def delete_user(user_id: str) -> None:
    """Delete user by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if user exists
        await cursor.execute("SELECT id FROM users WHERE id = ?", (user_id,))
        if not await cursor.fetchone():
            raise HTTPException(status_code=404, detail="User not found")
        
        await cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        await conn.commit()
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting user: {str(e)}")
    finally:
        await conn.close()


async def create_token(user_id: str, expires_at: float) -> str:
    """Create a token for a user"""
    import uuid
    import time
    token = f"{user_id}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("""
            INSERT INTO tokens (token, user_id, expires_at)
            VALUES (?, ?, ?)
        """, (token, user_id, expires_at))
        
        await conn.commit()
        return token
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating token: {str(e)}")
    finally:
        await conn.close()


async def verify_token(token: str) -> Optional[str]:
    """Verify token and return user_id if valid"""
    import time
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT user_id, expires_at FROM tokens WHERE token = ?", (token,))
        row = await cursor.fetchone()
        
        if not row:
            return None
        
        if time.time() > row["expires_at"]:
            # Token expired, delete it
            await cursor.execute("DELETE FROM tokens WHERE token = ?", (token,))
            await conn.commit()
            return None
        
        return row["user_id"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error verifying token: {str(e)}")
    finally:
        await conn.close()


async def delete_token(token: str) -> None:
    """Delete a token"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("DELETE FROM tokens WHERE token = ?", (token,))
        await conn.commit()
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting token: {str(e)}")
    finally:
        await conn.close()


def _row_to_user_response(row) -> UserResponse:
    """Convert database row to UserResponse"""
    # Safely access created_at and updated_at fields
    row_keys = list(row.keys()) if hasattr(row, 'keys') else []
    created_at = row["created_at"] if "created_at" in row_keys else None
    updated_at = row["updated_at"] if "updated_at" in row_keys else None
    
    return UserResponse(
        id=row["id"],
        name=row["name"],
        email=row["email"],
        mobile=row["mobile"],
        role=UserRole(row["role"]),
        tenant_id=row["tenant_id"],
        is_active=bool(row["is_active"]) if row["is_active"] is not None else False,
        last_login=row["last_login"],
        created_at=created_at,
        updated_at=updated_at,
    )


async def update_last_login(user_id: str) -> None:
    """Update the user's last_login timestamp."""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    try:
        await cursor.execute(
            "UPDATE users SET last_login = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), user_id),
        )
        await conn.commit()
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating last_login: {str(e)}")
    finally:
        await conn.close()

