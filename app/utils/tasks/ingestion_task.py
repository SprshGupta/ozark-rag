"""
Celery task for running the ingestion pipeline in the background.
"""
import asyncio
import uuid
from typing import Dict, Any
from app.utils.tasks.celery import celery_app
from app.utils.logger_utils import logger
from app.config.config import CeleryConfig
from app.services.ingestion.embedding.embedding import Embedding
from app.services.ingestion.vector_store.vector_store import VectorStore
from app.services.ingestion.data_extraction.data_extraction import DataExtractor
from app.services.ingestion.chunking.chunking import Chunking
from app.utils.db.ingestion import update_ingestion_stage, update_ingestion_status
from app.utils.db.data_source import update_data_source
from app.schemas.ingest import StatusEnum
from app.services.metrics import track_ingestion_embedding_cost
from app.utils.ingestion_utils import pre_process_text


@celery_app.task(bind=True, name="ingestion.process_ingestion", queue=CeleryConfig.TASK_QUEUE)
def process_ingestion_task(self, ingest_id: str, ingest_request_dict: Dict[str, Any]):
    """
    Celery task to process ingestion pipeline.
    
    This task runs the full ingestion pipeline:
    1. Data extraction
    2. Chunking
    3. Embedding
    4. Vector store indexing
    
    Args:
        ingest_id: The ingestion ID
        ingest_request_dict: Dictionary representation of IngestRequest
        
    Returns:
        Dictionary with ingestion result
    """
    # Run async function in sync context
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(
            _process_ingestion_async(ingest_id, ingest_request_dict)
        )
        return result
    except Exception as e:
        logger.error(f"Error in ingestion task {ingest_id}: {str(e)}", exc_info=True)
        raise
    finally:
        loop.close()


async def _process_ingestion_async(ingest_id: str, ingest_request_dict: Dict[str, Any]):
    """
    Async function that performs the actual ingestion work.
    
    Args:
        ingest_id: The ingestion ID
        ingest_request_dict: Dictionary representation of IngestRequest
        
    Returns:
        Dictionary with ingestion result
    """
    # Initialize services (these are stateless facades)
    embedding_provider = None
    if ingest_request_dict.get("embedding_provider") and isinstance(ingest_request_dict.get("embedding_provider"), dict):
        embedding_provider = ingest_request_dict.get("embedding_provider").get("provider")
    embedding_generator = Embedding(provider=embedding_provider)
    vector_store = VectorStore()
    llm_provider = ingest_request_dict.get("llm_provider") or None
    logger.info(f"[INGEST TASK] embedding_provider={embedding_provider} | llm_provider={llm_provider or 'config default'}")
    data_extractor = DataExtractor(llm_provider=llm_provider)
    chunking = Chunking()
    
    # Helper function to update stage status
    async def update_stage_status(stage_name: str, status: str, error: str = None):
        try:
            await update_ingestion_stage(ingest_id, stage_name, status, error)
            logger.info(
                f"Updated ingestion '{ingest_id}' stage '{stage_name}' to status '{status}'"
                f"{' with error: ' + str(error) if error else ''}"
            )
        except Exception as e:
            logger.error(f"Failed to update stage status: {str(e)}", exc_info=True)
    
    try:
        # Extract data from request dict
        source = ingest_request_dict["source"]
        tenant_id = ingest_request_dict["tenant_id"]
        agent_id = ingest_request_dict.get("agent_id") or source.get("agent_id")
        vector_db = ingest_request_dict.get("vector_db")
        
        # ========== STAGE 1: DATA EXTRACTION ==========
        await update_stage_status("data_extraction", "processing")
        
        # Determine data type from source
        source_type = source.get("source_type")
        document_type = source.get("document_type")
        source_url = source.get("source_url")
        
        # Use document_type if available, otherwise infer from source_type
        if document_type:
            data_type = document_type.lower()
            # Map html to web since HTML content from web URLs should be scraped
            if data_type == "html":
                data_type = "web"
        elif source_type == "web_url":
            data_type = "web"
        else:
            raise ValueError(f"Cannot determine data type from source_type: {source_type}")
        
        # Prepare extraction arguments
        extract_kwargs = {}
        if data_type == "web":
            extract_kwargs["url"] = source_url
        else:
            extract_kwargs["file_path"] = source_url
        
        # Handle special case for Excel with sheet_name
        if data_type in ("xls", "xlsx"):
            sheet_name = source.get("sheet_name", None)
            if sheet_name is not None:
                extract_kwargs["sheet_name"] = sheet_name
        # print(DataExtractor.MEDIA_TYPES.keys())
        if data_type in DataExtractor.MEDIA_TYPES.keys():
            extract_kwargs["tenant_id"] = tenant_id
        
        try:
            if data_type.lower() == "pdf":
                extract_kwargs["agent_id"] = agent_id
            # Call unified extraction method
            extracted_data = await data_extractor.extract(data_type, **extract_kwargs)
            
            # Validate extraction result
            if not extracted_data:
                raise ValueError(f"Extraction returned None for {data_type}")
            
            # Handle Excel special case (returns DataFrame or dict of DataFrames)
            if data_type in ("xls", "xlsx"):
                if isinstance(extracted_data, dict):
                    # Multiple sheets - concatenate all sheets with sheet names
                    sheet_texts = []
                    for sheet_name_key, df in extracted_data.items():
                        if df is not None and not df.empty:
                            sheet_texts.append(f"=== Sheet: {sheet_name_key} ===\n{df.to_csv(index=False)}")
                    
                    if not sheet_texts:
                        raise ValueError("Failed to extract Excel content - all sheets are empty")
                    
                    extracted_data = {"text": "\n\n".join(sheet_texts)}
                else:
                    # Single sheet
                    if extracted_data is None or extracted_data.empty:
                        raise ValueError("Failed to extract Excel content")
                    extracted_data = {"text": extracted_data.to_csv(index=False)}
            
            # Validate text content exists
            if not extracted_data.get('text'):
                raise ValueError(f"Failed to extract content - no text retrieved for {data_type}")
            
            logger.info(f"Extracted {len(extracted_data.get('text', ''))} chars from {data_type.upper()} at {source_url}")
            
        except Exception as e:
            logger.error(f"{data_type.upper()} extraction error: {e}", exc_info=True)
            await update_stage_status("data_extraction", "failed", str(e))
            raise
        
        if not extracted_data or not extracted_data.get('text'):
            raise ValueError("No extracted data available for processing")
        
        await update_stage_status("data_extraction", "completed")
        logger.info("✓ Data extraction completed")

        # ========== STAGE 2: CHUNKING ==========
        await update_stage_status("chunking", "processing")
        
        extracted_text = pre_process_text(extracted_data["text"])
        media_urls = extracted_data.get("media_urls") if isinstance(extracted_data, dict) else None
        if media_urls:
            source_id = source.get("source_id")
            if source_id:
                try:
                    await update_data_source(source_id, {"media_urls": media_urls})
                    logger.info(f"Updated media URLs for data source {source_id}")
                except Exception as e:
                    logger.warning(
                        f"Failed to update media URLs for data source {source_id}: {str(e)}",
                        exc_info=True
                    )
            else:
                logger.warning("Media URLs extracted but source_id is missing")
        pages = extracted_data.get("pages")
        if pages:
            # PDF with per-page data — chunk each page and carry its page number
            all_chunks = []
            for page in pages:
                page_chunks = await chunking.chunk_with_recursive(
                    text=page["text"],
                    source=source_url or "",
                    metadata={
                        "ingest_id": ingest_id,
                        "tenant_id": tenant_id,
                        "page_number": page["page_num"],
                    }
                )
                all_chunks.extend(page_chunks)
            chunks = all_chunks
            logger.info(f"Chunked {len(pages)} pages into {len(chunks)} chunks with page numbers")
            # Log per-page chunk count
            page_chunk_summary = {}
            for c in chunks:
                pg = c.get("metadata", {}).get("page_number")
                page_chunk_summary[pg] = page_chunk_summary.get(pg, 0) + 1
            for pg, count in sorted(page_chunk_summary.items()):
                logger.info(f"  Page {pg} → {count} chunk(s)")
        else:
            chunks = await chunking.chunk_with_recursive(
                text=extracted_text,
                source=source_url or "",
                metadata={
                    "ingest_id": ingest_id,
                    "tenant_id": tenant_id,
                }
            )
        
        if not chunks:
            await update_stage_status("chunking", "failed", "No chunks generated from extracted text")
            raise ValueError("No chunks generated from extracted text")
        
        await update_stage_status("chunking", "completed")
        logger.info("✓ Chunking completed")
        
        # ========== STAGE 3: EMBEDDING ==========
        await update_stage_status("embedding", "processing")
        
        try:
            texts = [chunk["text"] for chunk in chunks]

            embedding_model = "text-embedding-3-small"
            if ingest_request_dict.get("embedding_provider") and isinstance(ingest_request_dict.get("embedding_provider"), dict):
                embedding_model = ingest_request_dict["embedding_provider"].get("model", embedding_model)

            embeddings, num_embedding_requests = await embedding_generator.embed(
                texts, tenant_id=tenant_id, model_name=embedding_model
            )

            if not embeddings:
                raise ValueError("Empty embeddings list returned")

            if len(embeddings) != len(texts):
                logger.warning(f"Mismatch: {len(texts)} chunks but {len(embeddings)} embeddings")

            # Track ingestion embedding cost
            try:
                embedding_model = "text-embedding-3-small"
                embedding_prov = "openai"
                if ingest_request_dict.get("embedding_provider") and isinstance(ingest_request_dict.get("embedding_provider"), dict):
                    ep = ingest_request_dict["embedding_provider"]
                    embedding_model = ep.get("model", embedding_model)
                    embedding_prov = ep.get("provider", embedding_prov)

                await track_ingestion_embedding_cost(
                    agent_id=agent_id,
                    tenant_id=tenant_id,
                    src_id=source.get("source_id", ingest_id),
                    embedding_model=embedding_model,
                    embedding_provider=embedding_prov,
                    texts=texts,
                    num_requests=num_embedding_requests,
                )
            except Exception as cost_err:
                logger.warning(f"Ingestion cost tracking failed (non-critical): {cost_err}")
            
            # Verify all embeddings have same dimension
            dims = [len(emb) for emb in embeddings]
            if len(set(dims)) > 1:
                logger.error(f"Inconsistent embedding dimensions: {set(dims)}")
            else:
                logger.info(f"✓ All embeddings have consistent dimension: {dims[0]}")
            
            await update_stage_status("embedding", "completed")
            logger.info("✓ Embedding completed")
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {type(e).__name__}: {str(e)}", exc_info=True)
            await update_stage_status("embedding", "failed", str(e))
            raise
        
        # ========== STAGE 4: VECTOR STORE INDEXING ==========
        await update_stage_status("vector_store", "processing")
        
        try:
            # Get collection_name from vector_db or use default pattern
            collection_name = None
            if vector_db:
                if isinstance(vector_db, dict):
                    collection_name = vector_db.get("collection_name")
                elif hasattr(vector_db, "collection_name"):
                    collection_name = vector_db.collection_name
            
            # If no collection_name from vector_db, use default pattern
            if not collection_name:
                collection_name = f"{tenant_id}_{agent_id}"
            


            await vector_store.upsert(
                collection_name=collection_name,
                ids=[str(uuid.uuid4()) for _ in range(len(texts))],
                embeddings=embeddings,
                documents=texts,
                metadatas=[
                    {
                        "source": source_url,
                        "source_id": source.get("source_id"),
                        "source_type": source_type,
                        "document_type": document_type,
                        "tenant_id": tenant_id,
                        "agent_id": agent_id,
                        "page": chunk.get("metadata", {}).get("page_number"),
                    }
                    for chunk in chunks
                ]
            )
            
            await update_stage_status("vector_store", "completed")
            logger.info("✓ Data indexed into ChromaDB successfully")
        except Exception as e:
            logger.error(f"Failed to index into vector store: {str(e)}", exc_info=True)
            await update_stage_status("vector_store", "failed", str(e))
            raise
        
        return {
            "ingest_id": ingest_id,
            "status": "completed",
            "message": "Ingestion pipeline completed successfully"
        }
        
    except Exception as e:
        logger.error(f"Ingestion task failed for {ingest_id}: {str(e)}", exc_info=True)
        # Try to update the overall ingestion status to failed
        try:
            await update_ingestion_status(ingest_id, status=StatusEnum.failed.value, error=str(e))
        except Exception as update_error:
            logger.error(f"Failed to update ingestion status: {str(update_error)}", exc_info=True)
        raise

