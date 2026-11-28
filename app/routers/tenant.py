from typing import List
from fastapi import APIRouter
from schemas.tenant import TenantCreate, TenantUpdate, TenantResponse
from utils.db import tenant as tenant_db

router = APIRouter(prefix="/tenant", tags=["tenant"])


@router.post("/create", response_model=TenantResponse, status_code=201)
async def create_tenant(tenant: TenantCreate):
    """Create a new tenant"""
    return await tenant_db.create_tenant(tenant)


@router.get("/list/{tenant_id}", response_model=TenantResponse)
async def read_tenant(tenant_id: str):
    """Get tenant by ID"""
    return await tenant_db.get_tenant_by_id(tenant_id)


@router.get("/list", response_model=List[TenantResponse])
async def read_all_tenants():
    """Get all tenants"""
    return await tenant_db.get_all_tenants()


@router.put("/update/{tenant_id}", response_model=TenantResponse)
async def update_tenant(tenant_id: str, tenant_update: TenantUpdate):
    """Update tenant by ID"""
    return await tenant_db.update_tenant(tenant_id, tenant_update)


@router.delete("/delete/{tenant_id}", status_code=204)
async def delete_tenant(tenant_id: str):
    """Delete tenant by ID"""
    await tenant_db.delete_tenant(tenant_id)
    return None

