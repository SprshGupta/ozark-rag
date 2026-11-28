"""
Celery configuration and task management utilities.

This module provides:
- Celery app instance with configuration
- CeleryTaskManager class for managing Celery tasks
- Shared tasks for background processing
- Function to start Celery worker on app startup
"""
import os
import sys
import threading
from typing import Optional, Dict, Any
from celery import Celery
from celery.result import AsyncResult
from kombu import Queue
from app.config.config import CeleryConfig, AppConfig
from app.utils.logger_utils import logger

# Add Python path for imports
sys.path.insert(0, AppConfig.PYTHON_PATH)

# Create Celery app instance
celery_app = Celery(
    "intellirag",
    broker=CeleryConfig.BROKER_URL,
    backend=CeleryConfig.RESULT_BACKEND,
)

# Configure Celery
celery_app.conf.update(
    task_serializer=CeleryConfig.TASK_SERIALIZER,
    accept_content=CeleryConfig.ACCEPT_CONTENT,
    result_serializer=CeleryConfig.RESULT_SERIALIZER,
    timezone=CeleryConfig.TIMEZONE,
    enable_utc=CeleryConfig.ENABLE_UTC,
    task_track_started=CeleryConfig.TASK_TRACK_STARTED,
    task_time_limit=CeleryConfig.TASK_TIME_LIMIT,
    task_soft_time_limit=CeleryConfig.TASK_SOFT_TIME_LIMIT,
    task_always_eager=False,  # Set to True for testing (synchronous execution)
    task_eager_propagates=True,
    # Auto-discover tasks from the tasks module
    imports=("app.utils.tasks.ingestion_task",),
    # Use configured worker pool (defaults to 'solo' for macOS compatibility)
    # Options: 'solo' (single-threaded, macOS-safe), 'threads' (multi-threaded, macOS-safe), 'prefork' (Linux)
    worker_pool=CeleryConfig.WORKER_POOL,
    # Configure queue to only consume tasks from this app
    task_default_queue=CeleryConfig.TASK_QUEUE,
    task_default_exchange=CeleryConfig.TASK_QUEUE,
    task_default_exchange_type="direct",
    task_default_routing_key=CeleryConfig.TASK_QUEUE,
    # Only consume from the configured queue
    task_queues=(Queue(CeleryConfig.TASK_QUEUE, routing_key=CeleryConfig.TASK_QUEUE),),
)

# Global variable to track worker thread
_worker_thread: Optional[threading.Thread] = None


class CeleryTaskManager:
    """
    Utility class for managing Celery tasks.
    
    Provides methods to:
    - Get task status
    - Get task result
    - Cancel tasks
    - Check if task exists
    """
    
    @staticmethod
    def get_task_status(task_id: str) -> Dict[str, Any]:
        """
        Get the status of a Celery task.
        
        Args:
            task_id: The Celery task ID
            
        Returns:
            Dictionary containing task status information:
            - task_id: The task ID
            - status: Task status (PENDING, STARTED, SUCCESS, FAILURE, RETRY, REVOKED)
            - result: Task result if completed, None otherwise
            - error: Error message if task failed, None otherwise
            - traceback: Traceback if task failed, None otherwise
        """
        try:
            task_result = AsyncResult(task_id, app=celery_app)
            
            response = {
                "task_id": task_id,
                "status": task_result.state,
                "result": None,
                "error": None,
                "traceback": None,
            }
            
            if task_result.state == "PENDING":
                # Task is waiting to be processed
                response["message"] = "Task is waiting to be processed"
            elif task_result.state == "STARTED":
                # Task is currently being processed
                response["message"] = "Task is being processed"
            elif task_result.state == "SUCCESS":
                # Task completed successfully
                response["result"] = task_result.result
                response["message"] = "Task completed successfully"
            elif task_result.state == "FAILURE":
                # Task failed
                response["error"] = str(task_result.info) if task_result.info else "Task failed"
                response["traceback"] = task_result.traceback if hasattr(task_result, "traceback") else None
                response["message"] = "Task failed"
            elif task_result.state == "RETRY":
                # Task is being retried
                response["message"] = "Task is being retried"
            elif task_result.state == "REVOKED":
                # Task was revoked/cancelled
                response["message"] = "Task was cancelled"
            else:
                response["message"] = f"Unknown task state: {task_result.state}"
            
            return response
        except Exception as e:
            logger.error(f"Error getting task status for {task_id}: {str(e)}", exc_info=True)
            return {
                "task_id": task_id,
                "status": "ERROR",
                "error": str(e),
                "message": "Error retrieving task status"
            }
    
    @staticmethod
    def get_task_result(task_id: str) -> Optional[Any]:
        """
        Get the result of a completed Celery task.
        
        Args:
            task_id: The Celery task ID
            
        Returns:
            Task result if available, None otherwise
        """
        try:
            task_result = AsyncResult(task_id, app=celery_app)
            if task_result.ready():
                return task_result.result
            return None
        except Exception as e:
            logger.error(f"Error getting task result for {task_id}: {str(e)}", exc_info=True)
            return None
    
    @staticmethod
    def cancel_task(task_id: str) -> bool:
        """
        Cancel a Celery task.
        
        Args:
            task_id: The Celery task ID
            
        Returns:
            True if task was cancelled, False otherwise
        """
        try:
            celery_app.control.revoke(task_id, terminate=True)
            logger.info(f"Task {task_id} cancelled")
            return True
        except Exception as e:
            logger.error(f"Error cancelling task {task_id}: {str(e)}", exc_info=True)
            return False
    
    @staticmethod
    def task_exists(task_id: str) -> bool:
        """
        Check if a task exists.
        
        Args:
            task_id: The Celery task ID
            
        Returns:
            True if task exists, False otherwise
        """
        try:
            task_result = AsyncResult(task_id, app=celery_app)
            # If we can create an AsyncResult, the task exists (even if it's pending)
            return True
        except Exception:
            return False


def start_celery_worker():
    """
    Start Celery worker in a background thread.
    
    This function starts a Celery worker that will process tasks in the background.
    The worker runs in a separate thread so it doesn't block the main application.
    
    Note: This is useful for development. In production, you may want to run
    Celery workers as separate processes using: celery -A app.utils.tasks.celery worker
    """
    global _worker_thread
    
    if _worker_thread is not None and _worker_thread.is_alive():
        logger.warning("Celery worker thread is already running")
        return
    
    def run_worker():
        """Run Celery worker in this thread"""
        try:
            logger.info(f"Starting Celery worker with pool: {CeleryConfig.WORKER_POOL}...")
            # Build worker arguments
            worker_args = [
                "worker",
                "--loglevel=info",
                f"--pool={CeleryConfig.WORKER_POOL}",  # Use configured pool type
                "--hostname=worker@%h",  # Worker hostname
                f"--queues={CeleryConfig.TASK_QUEUE}",  # Only consume from configured queue
            ]
            
            # Add concurrency for pools that support it (threads, prefork)
            if CeleryConfig.WORKER_POOL in ["threads", "prefork"]:
                worker_args.append("--concurrency=4")
            
            celery_app.worker_main(argv=worker_args)
        except Exception as e:
            logger.error(f"Error starting Celery worker: {str(e)}", exc_info=True)
    
    _worker_thread = threading.Thread(target=run_worker, daemon=True, name="CeleryWorker")
    _worker_thread.start()
    logger.info("Celery worker thread started")


def stop_celery_worker():
    """
    Stop the Celery worker thread.
    
    Note: This is a graceful shutdown. The worker will finish current tasks
    before stopping.
    """
    global _worker_thread
    
    if _worker_thread is None or not _worker_thread.is_alive():
        logger.warning("Celery worker thread is not running")
        return
    
    try:
        logger.info("Stopping Celery worker...")
        # Send shutdown signal to worker
        celery_app.control.shutdown()
        _worker_thread.join(timeout=10)  # Wait up to 10 seconds for thread to finish
        if _worker_thread.is_alive():
            logger.warning("Celery worker thread did not stop gracefully")
        else:
            logger.info("Celery worker stopped successfully")
        _worker_thread = None
    except Exception as e:
        logger.error(f"Error stopping Celery worker: {str(e)}", exc_info=True)

