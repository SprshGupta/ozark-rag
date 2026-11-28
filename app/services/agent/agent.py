"""
Agent Service
Main service class for managing agents and their related functionality.
"""
from typing import Optional
from app.services.agent.starter_questions import StarterQuestionsService
from app.utils.db import agent as agent_db
from app.schemas.agent import AgentResponse
from app.utils.logger_utils import logger


class Agent:
    """
    Main Agent service class that provides access to agent-related functionality.
    
    This class acts as a facade, providing access to various agent services
    through properties like `questions` for starter questions functionality.
    
    Example usage:
        agent = Agent(agent_id="some-id")
        questions = await agent.questions.generate_starter_questions(...)
        await agent.questions.update_agent_starter_questions(agent_id, questions)
    """
    
    def __init__(self, agent_id: Optional[str] = None):
        """
        Initialize the Agent service.
        
        Args:
            agent_id: Optional agent ID. If provided, the agent data will be loaded.
        """
        self._agent_id = agent_id
        self._agent_data: Optional[AgentResponse] = None
        self._questions_service: Optional[StarterQuestionsService] = None
        
        if agent_id:
            # Load agent data if agent_id is provided
            # Note: This is async, so we'll load it lazily when needed
            pass
    
    async def load(self) -> AgentResponse:
        """
        Load agent data from the database.
        
        Returns:
            AgentResponse object with agent data
            
        Raises:
            HTTPException: If agent is not found
        """
        if not self._agent_id:
            raise ValueError("agent_id is required to load agent data")
        
        if not self._agent_data:
            self._agent_data = await agent_db.get_agent_by_id(self._agent_id)
        
        return self._agent_data
    
    @property
    def agent_id(self) -> Optional[str]:
        """Get the agent ID"""
        return self._agent_id
    
    @property
    def agent_data(self) -> Optional[AgentResponse]:
        """Get the loaded agent data"""
        return self._agent_data
    
    @property
    def questions(self) -> StarterQuestionsService:
        """
        Get the StarterQuestionsService instance for this agent.
        
        This allows calling methods like:
        - agent.questions.generate_starter_questions(...)
        - agent.questions.smart_generate_starter_questions(...)
        - agent.questions.update_agent_starter_questions(...)
        - etc.
        
        Returns:
            StarterQuestionsService instance
        """
        if self._questions_service is None:
            self._questions_service = StarterQuestionsService()
        
        return self._questions_service
    
    async def refresh(self) -> AgentResponse:
        """
        Refresh agent data from the database.
        
        Returns:
            Updated AgentResponse object
        """
        if not self._agent_id:
            raise ValueError("agent_id is required to refresh agent data")
        
        self._agent_data = await agent_db.get_agent_by_id(self._agent_id)
        return self._agent_data

