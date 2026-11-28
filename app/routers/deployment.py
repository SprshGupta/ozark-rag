from typing import List, Optional

from fastapi import APIRouter, HTTPException, Depends, Header

from app.utils.base_utils import is_valid_uuid, generate_slug_from_name
from schemas.deployment import DeploymentCreate, DeploymentUpdate, DeploymentResponse
from schemas.agent import AgentUpdate, Deployment
from utils.db import deployment as deployment_db
from utils.db import agent as agent_db
from app.utils.logger_utils import logger
from app.routers.auth import get_current_user

router = APIRouter(prefix="/deployment", tags=["deployment"])


async def generate_unique_slug(base_slug: str) -> str:
    """
    Generate a unique slug by appending a number if the base slug already exists.
    
    Args:
        base_slug: The base slug to make unique
        
    Returns:
        A unique slug string
    """
    slug = base_slug
    counter = 1
    
    while True:
        try:
            # Check if slug exists
            await deployment_db.get_deployment_by_slug(slug)
            # If we get here, slug exists, so try with a number
            slug = f"{base_slug}-{counter}"
            counter += 1
        except HTTPException as e:
            if e.status_code == 404:
                # Slug doesn't exist, which is good - we can use it
                break
            else:
                # Some other error, re-raise
                raise
    
    return slug


@router.post("/create", response_model=DeploymentResponse, status_code=201)
async def create_deployment(
    deployment: DeploymentCreate,
    current_user: dict = Depends(get_current_user)
):
    """Create a new deployment"""
    try:
        # Validate agent exists
        try:
            agent = await agent_db.get_agent_by_id(deployment.agent_id)
        except HTTPException:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        # Auto-fill tenant_id from agent or auth token if not provided
        if agent.tenant_id:
            deployment.tenant_id = agent.tenant_id
        elif current_user.get("tenant_id"):
            deployment.tenant_id = current_user.get("tenant_id")
        elif not deployment.tenant_id or not is_valid_uuid(deployment.tenant_id):
            # If no tenant_id can be determined, raise an error
            raise HTTPException(
                status_code=400,
                detail="tenant_id is required. Could not determine tenant_id from agent or current user."
            )
        
        # Check if agent already has a deployment (one agent can only have one deployment)
        existing_deployment = await deployment_db.get_deployment_by_agent_id(deployment.agent_id)
        if existing_deployment:
            raise HTTPException(
                status_code=400,
                detail=f"Agent '{deployment.agent_id}' already has a deployment. Each agent can only have one deployment."
            )
        
        # Generate slug from name if not provided
        if not deployment.slug:
            base_slug = generate_slug_from_name(deployment.name)
            deployment.slug = await generate_unique_slug(base_slug)
        else:
            # Validate slug uniqueness if provided
            try:
                existing = await deployment_db.get_deployment_by_slug(deployment.slug)
                raise HTTPException(status_code=400, detail=f"Deployment with slug '{deployment.slug}' already exists")
            except HTTPException as e:
                if e.status_code == 404:
                    # Slug doesn't exist, which is good
                    pass
                else:
                    raise
        
        created_deployment = await deployment_db.create_deployment(deployment)
        
        # Update agent's deployment field with the new deployment
        try:
            # Create Deployment object for the agent's deployment field (single object, not a list)
            agent_deployment = Deployment(
                deployment_id=created_deployment.deployment_id,
                slug=created_deployment.slug
            )
            
            # Update agent with the new deployment (single object)
            agent_update = AgentUpdate(deployment=agent_deployment)
            await agent_db.update_agent(deployment.agent_id, agent_update)
            logger.info(f"Updated agent {deployment.agent_id} with deployment {created_deployment.deployment_id}")
        except Exception as e:
            # Log error but don't fail the deployment creation
            logger.error(f"Error updating agent deployment field: {str(e)}", exc_info=True)
        
        return created_deployment
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating deployment: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error creating deployment: {str(e)}")


@router.get("/list/{deployment_id}", response_model=DeploymentResponse)
async def read_deployment(
    deployment_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Get deployment by ID"""
    return await deployment_db.get_deployment_by_id(deployment_id)


@router.get("/list", response_model=List[DeploymentResponse])
async def read_all_deployments(
    agent_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    current_user: dict = Depends(get_current_user)
):
    """Get all deployments, optionally filtered by agent_id and/or tenant_id"""
    return await deployment_db.get_all_deployments(agent_id, tenant_id)


@router.get("/slug/{slug}", response_model=DeploymentResponse)
async def read_deployment_by_slug(slug: str, authorization: Optional[str] = Header(None)):
    """Get deployment by slug"""
    deployment = await deployment_db.get_deployment_by_slug(slug)
    
    # Check if authentication is required
    if not deployment.is_public and deployment.require_auth:
        # Try to get the current user if token is provided
        current_user = None
        if authorization and authorization.startswith("Bearer "):
            token = authorization.split(" ")[1]
            try:
                current_user = await get_current_user(token)
            except HTTPException:
                current_user = None
        
        # If no user is authenticated, return authentication required error
        if not current_user:
            raise HTTPException(
                status_code=401,
                detail={
                    "error": "authentication_required",
                    "message": "Please log in to access this chatbot"
                }
            )
    
    return deployment


@router.put("/update/{deployment_id}", response_model=DeploymentResponse)
async def update_deployment(
    deployment_id: str,
    deployment_update: DeploymentUpdate,
    current_user: dict = Depends(get_current_user)
):
    """Update deployment by ID"""
    try:
        # If slug is being updated, check uniqueness
        if deployment_update.slug:
            try:
                existing = await deployment_db.get_deployment_by_slug(deployment_update.slug)
                if existing.deployment_id != deployment_id:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Deployment with slug '{deployment_update.slug}' already exists"
                    )
            except HTTPException as e:
                if e.status_code == 404:
                    # Slug doesn't exist, which is good
                    pass
                elif e.status_code == 400:
                    raise
                else:
                    raise
        
        return await deployment_db.update_deployment(deployment_id, deployment_update)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating deployment: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error updating deployment: {str(e)}")


@router.delete("/delete/{deployment_id}", status_code=204)
async def delete_deployment(
    deployment_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Delete deployment by ID"""
    try:
        # Get deployment to find associated agent
        try:
            deployment = await deployment_db.get_deployment_by_id(deployment_id)
            agent_id = deployment.agent_id
        except HTTPException:
            # If deployment doesn't exist, still try to delete (idempotent)
            agent_id = None
        
        # Delete the deployment
        await deployment_db.delete_deployment(deployment_id)
        
        # Update agent's deployment field to None if agent exists
        if agent_id:
            try:
                agent_update = AgentUpdate(deployment=None)
                await agent_db.update_agent(agent_id, agent_update)
                logger.info(f"Cleared deployment field for agent {agent_id} after deleting deployment {deployment_id}")
            except Exception as e:
                # Log error but don't fail the deletion
                logger.warning(f"Error clearing agent deployment field: {str(e)}", exc_info=True)
        
        return None
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting deployment {deployment_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error deleting deployment: {str(e)}")

