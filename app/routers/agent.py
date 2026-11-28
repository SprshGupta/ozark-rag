from typing import List, Optional
import tempfile
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from app.utils.base_utils import is_valid_uuid, _is_base64_data, _decode_base64_image
from schemas.agent import AgentCreate, AgentUpdate, AgentResponse
from utils.db import agent as agent_db
from app.utils.db.agent import sync_all_agents_ingestions_count
from utils.db import deployment as deployment_db
from app.services.agent.agent import Agent
from app.utils.logger_utils import logger
from app.utils.db.ingestion import get_all_ingestions, delete_ingestion as delete_ingestion_from_db
from app.utils.db.data_source import get_data_source_by_id, delete_data_source
from app.utils.storage.storage import Storage
from app.config.config import StorageConfig
from app.utils.state.app_state_utils import get_vector_store
from app.routers.auth import get_current_user

router = APIRouter(prefix="/agent", tags=["agent"])

def _is_bucket_url(url: Optional[str]) -> bool:
    if not url:
        return False
    return url.startswith("https://") and (
        "s3" in url.lower() or "amazonaws.com" in url.lower()
    )


async def generate_starter_questions_background(agent_id: str, agent_name: str, agent_description: Optional[str] = None, agent_type: Optional[str] = None, llm_provider: Optional[str] = None):
    """Background task to generate starter questions for an agent"""
    try:
        agent = Agent(agent_id=agent_id)
        questions = await agent.questions.generate_starter_questions(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_description=agent_description,
            agent_type=agent_type or 'rag',
            llm_provider=llm_provider,
        )
        await agent.questions.update_agent_starter_questions(agent_id, questions)
        logger.info(f"Successfully generated and saved starter questions for agent {agent_id}")
    except Exception as e:
        logger.error(f"Error generating starter questions in background for agent {agent_id}: {e}", exc_info=True)


@router.post("/create", response_model=AgentResponse, status_code=201)
async def create_agent(
    agent: AgentCreate, 
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Create a new agent"""
    logo_data = agent.logo_url
    should_upload_logo = _is_base64_data(logo_data)
    if should_upload_logo:
        agent.logo_url = None

    # Auto-fill owner and owner_user_id from auth token
    if not agent.owner_user_id or not is_valid_uuid(agent.owner_user_id):
        agent.owner_user_id = current_user["id"]
        agent.owner = current_user["name"]
    
    # Auto-fill tenant_id from auth token if not provided
    if not agent.tenant_id or not is_valid_uuid(agent.tenant_id):
        agent.tenant_id = current_user.get("tenant_id")
    
    # In production we could validate tenant_id exists; for now we trust it
    created_agent = await agent_db.create_agent(agent)

    if should_upload_logo and logo_data:
        temp_path = None
        try:
            image_bytes, extension = _decode_base64_image(logo_data)
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{extension}") as temp_file:
                temp_file.write(image_bytes)
                temp_path = temp_file.name

            destination_path = f"{StorageConfig.PathConfig.MEDIA_PATH}/{created_agent.id}/logo.{extension}"
            logo_url = await Storage.Aws.upload(
                source_path=temp_path,
                destination_path=destination_path
            )

            created_agent = await agent_db.update_agent(
                created_agent.id,
                AgentUpdate(logo_url=logo_url)
            )
        except Exception as e:
            logger.error(f"Failed to upload agent logo for {created_agent.id}: {str(e)}")
            raise HTTPException(status_code=500, detail="Failed to upload agent logo.")
        finally:
            if temp_path:
                try:
                    import os
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up temp logo file {temp_path}: {cleanup_error}")
    
    # Generate starter questions in background
    background_tasks.add_task(
        generate_starter_questions_background,
        agent_id=created_agent.id,
        agent_name=created_agent.name,
        agent_description=created_agent.description,
        agent_type=created_agent.type,
        llm_provider=created_agent.llm_provider.provider if created_agent.llm_provider else None,
    )
    
    return created_agent


@router.get("/list/{agent_id}", response_model=AgentResponse)
async def read_agent(agent_id: str):
    """Get agent by ID"""
    return await agent_db.get_agent_by_id(agent_id)


@router.get("/list", response_model=List[AgentResponse])
async def read_all_agents(tenant_id: Optional[str] = None, page: Optional[int] = None, size: Optional[int] = None):
    """Get all agents, optionally filtered by tenant_id. Paginates if page and size are provided."""
    return await agent_db.get_all_agents(tenant_id, page, size)


@router.put("/update/{agent_id}", response_model=AgentResponse)
async def update_agent(agent_id: str, agent_update: AgentUpdate):
    """Update agent by ID"""
    logo_data = agent_update.logo_url
    should_upload_logo = _is_base64_data(logo_data)
    if should_upload_logo and logo_data:
        temp_path = None
        try:
            try:
                existing_agent = await agent_db.get_agent_by_id(agent_id)
                if _is_bucket_url(existing_agent.logo_url):
                    try:
                        await Storage.Aws.delete(s3_url=existing_agent.logo_url)
                        logger.info(f"Deleted previous agent logo from S3: {existing_agent.logo_url}")
                    except Exception as e:
                        logger.warning(
                            f"Failed to delete previous agent logo {existing_agent.logo_url}: {str(e)}"
                        )
            except Exception as e:
                logger.warning(f"Failed to fetch existing agent {agent_id} for logo cleanup: {str(e)}")

            image_bytes, extension = _decode_base64_image(logo_data)
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{extension}") as temp_file:
                temp_file.write(image_bytes)
                temp_path = temp_file.name

            destination_path = f"{StorageConfig.PathConfig.MEDIA_PATH}/{agent_id}/logo.{extension}"
            logo_url = await Storage.Aws.upload(
                source_path=temp_path,
                destination_path=destination_path
            )
            agent_update.logo_url = logo_url
        except Exception as e:
            logger.error(f"Failed to upload agent logo for {agent_id}: {str(e)}")
            raise HTTPException(status_code=500, detail="Failed to upload agent logo.")
        finally:
            if temp_path:
                try:
                    import os
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up temp logo file {temp_path}: {cleanup_error}")

    return await agent_db.update_agent(agent_id, agent_update)


@router.delete("/delete/{agent_id}", status_code=204)
async def delete_agent(
    agent_id: str,
    vector_store=Depends(get_vector_store)
):
    """Delete agent by ID and all associated ingestions and deployment"""
    try:
        # Get agent to check for deployment
        try:
            agent = await agent_db.get_agent_by_id(agent_id)
        except HTTPException:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        # Delete deployment if agent has one (deployment is now a single object, not a list)
        if agent.deployment and agent.deployment.deployment_id:
            try:
                await deployment_db.delete_deployment(agent.deployment.deployment_id)
                logger.info(f"Deleted deployment {agent.deployment.deployment_id} for agent {agent_id}")
            except HTTPException as e:
                if e.status_code == 404:
                    # Deployment already deleted or doesn't exist, that's okay
                    logger.warning(f"Deployment {agent.deployment.deployment_id} not found, skipping deletion")
                else:
                    logger.warning(f"Error deleting deployment {agent.deployment.deployment_id}: {str(e)}. Continuing with agent deletion.")
            except Exception as e:
                logger.warning(f"Error deleting deployment {agent.deployment.deployment_id}: {str(e)}. Continuing with agent deletion.", exc_info=True)

        # Delete agent's collection of documents from Chroma vector store
        collection_name = f"{agent.tenant_id}_{agent.id}"

        deleted = vector_store.delete_collection(collection_name=collection_name)
        if deleted:
            logger.info(f"Deleted Chroma collection '{collection_name}' for agent {agent_id}")
        else:
            logger.warning(f"Failed to delete Chroma collection '{collection_name}' (collection may not exist)")

        # Get all ingestions for this agent
        ingestions = await get_all_ingestions(agent_id=agent_id)
        
        # Delete each ingestion (similar to delete_ingestion endpoint logic)
        for ingestion_data in ingestions:
            ingest_id = ingestion_data["ingest_id"]
            source_id = ingestion_data["source_id"]
            
            try:
                # Get source data to retrieve source_url
                try:
                    source_data = await get_data_source_by_id(source_id)
                    source_url = source_data.source_url
                    media_urls = source_data.media_urls
                    
                    # Delete source file from S3 if it's an S3 URL
                    if _is_bucket_url(source_url):
                        try:
                            await Storage.Aws.delete(s3_url=source_url)
                            logger.info(f"Deleted source file from S3: {source_url}")
                        except Exception as e:
                            logger.warning(f"Failed to delete source file from S3: {str(e)}. Continuing with other deletions.")

                    # Delete media files from S3 if any
                    if media_urls:
                        for media_url in media_urls:
                            if not _is_bucket_url(media_url):
                                continue
                            try:
                                await Storage.Aws.delete(s3_url=media_url)
                                logger.info(f"Deleted media file from S3: {media_url}")
                            except Exception as e:
                                logger.warning(f"Failed to delete media file from S3: {str(e)}. Continuing with other deletions.")
                except HTTPException as e:
                    if e.status_code != 404:
                        logger.warning(f"Failed to retrieve source data for deletion: {str(e)}")
                except Exception as e:
                    logger.warning(f"Error retrieving source data: {str(e)}. Continuing with other deletions.")

                # Delete data source from database
                try:
                    await delete_data_source(source_id)
                    logger.info(f"Deleted data source {source_id} from database")
                except HTTPException as e:
                    if e.status_code != 404:
                        logger.warning(f"Failed to delete data source {source_id}: {str(e)}")
                except Exception as e:
                    logger.warning(f"Error deleting data source {source_id}: {str(e)}. Continuing with other deletions.")
                
                # Delete ingestion from database
                await delete_ingestion_from_db(ingest_id)
                logger.info(f"Deleted ingestion {ingest_id} from database")
                
            except Exception as e:
                logger.error(f"Error deleting ingestion {ingest_id}: {str(e)}. Continuing with other ingestions.", exc_info=True)
                continue
        
        # Delete the agent after all ingestions are deleted
        await agent_db.delete_agent(agent_id)
        logger.info(f"Deleted agent {agent_id} and all associated ingestions")
        return None
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting agent {agent_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error deleting agent: {str(e)}")


@router.post("/agent-document-count-update", status_code=200)
async def sync_ingestions_count():
    """
    Recalculate document_ingestions_count for all agents by counting their
    actual ingestion records and updating the field in the database.
    Returns a list of all agents with their updated counts.
    """
    updated = await sync_all_agents_ingestions_count()
    return {"synced": len(updated), "agents": updated}


@router.get("/config/{agent_id}")
async def get_agent_config(agent_id: str):
    """
    Get consolidated agent config for use by ingestion and search pipelines.
    Returns a consolidated config object with all agent settings.
    """
    try:
        agent = await agent_db.get_agent_by_id(agent_id)
    except HTTPException as e:
        # propagate 404 / server errors
        raise e
    
    # Return a simplified consolidated config with remaining agent metadata
    return {
        "agent_id": agent.id,
        "tenant_id": agent.tenant_id,
        "name": agent.name,
        "domain": agent.domain,
        "category": agent.category,
        "document_ingestions_count": agent.document_ingestions_count,
        "description": agent.description,
        "type": agent.type,
        "status": agent.status,
        "owner_user_id": agent.owner_user_id,
        "owner": agent.owner,
        "created_at": agent.created_at,
        "updated_at": agent.updated_at,
        "last_run": agent.last_run,
        "success_rate": agent.success_rate,
        "latency": agent.latency,
        "total_requests": agent.total_requests,
        "average_cost_per_request": agent.average_cost_per_request,
        "average_time_to_first_token_per_request": agent.average_time_to_first_token_per_request,
        "average_latency": agent.average_latency,
        "tags": agent.tags,
        "metadata": agent.metadata,
        "logo_url": agent.logo_url,
        "deployment": agent.deployment,
        "document_ids": agent.document_ids,
        "starter_questions": agent.starter_questions,
        "vector_db": agent.vector_db,
        "prompts": agent.prompts,
    }

