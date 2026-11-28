"""
Starter Questions Service
Generates and manages starter questions for agents based on their knowledge base and configuration.
"""
import re
from typing import List, Optional
from app.utils.logger_utils import logger
from app.utils.db import agent as agent_db
from app.services.llm.llm_clients import LLMClients
from app.config.config import StarterQuestionsConfig

_STARTER_QUESTIONS_SYSTEM_PROMPT = (
    "You are an AI assistant that generates starter questions for a chatbot. "
    "Return only a numbered list of exactly 3 questions. "
    "Do not include any explanations, headers, or extra text."
)


class StarterQuestionsService:
    """Service for generating and managing starter questions for agents"""
    
    async def get_knowledge_base_summary(self, agent_id: str, max_files: int = 5) -> str:
        """
        Get a concise summary of the agent's knowledge base from data sources.
        
        Args:
            agent_id: The agent's unique identifier
            max_files: Maximum number of file names to include in summary
            
        Returns:
            A string summary of the knowledge base
        """
        try:
            # Get all data sources for this agent using data_source utils
            from app.utils.db import data_source as data_source_db
            
            sources = await data_source_db.get_data_sources_by_agent_id(agent_id, status="active")
            
            if not sources:
                return "No documents uploaded yet"
            
            file_count = len(sources)
            file_names = []
            for source in sources[:max_files]:
                if source.source_url:
                    file_names.append(source.source_url)
            
            summary = f"{file_count} document(s) including: {', '.join(file_names)}"
            
            if file_count > max_files:
                summary += f", and {file_count - max_files} more"
            
            return summary
                
        except Exception as e:
            logger.error(f"Error getting knowledge base summary for agent {agent_id}: {e}")
            return "Knowledge base information unavailable"
    
    def extract_questions_from_response(self, response: str) -> List[str]:
        """
        Extract questions from LLM response.
        Expected format:
        1. Question one here
        2. Question two here
        3. Question three here
        
        Args:
            response: The LLM's response containing questions
            
        Returns:
            List of extracted questions (max 3)
        """
        lines = response.strip().split('\n')
        questions = []
        
        for line in lines:
            # Remove numbering: "1. ", "2. ", "3. ", etc.
            clean = re.sub(r'^\d+\.\s*', '', line.strip())
            # Remove bullet points: "- ", "• ", etc.
            clean = re.sub(r'^[-•]\s*', '', clean)
            
            # Basic validation: must be a question and reasonable length
            if clean and (clean.endswith('?') or len(clean) > 15):
                # Ensure it ends with a question mark
                if not clean.endswith('?'):
                    clean += '?'
                questions.append(clean)
        
        # Return max 3 questions
        return questions[:3]
    
    def get_default_questions(self, agent_type: str = 'rag') -> List[str]:
        """
        Get fallback default questions based on agent type.
        
        Args:
            agent_type: The type of agent ('rag', 'basic', 'custom')
            
        Returns:
            List of 3 default questions
        """
        default_by_type = {
            'rag': [
                "What information do you have access to?",
                "How can you help me?",
                "What topics can you answer questions about?"
            ],
            'basic': [
                "What can you help me with?",
                "How do you work?",
                "What kind of questions can I ask?"
            ],
            'custom': [
                "What are your capabilities?",
                "How can I use you effectively?",
                "What tasks can you help with?"
            ]
        }
        
        return default_by_type.get(agent_type, default_by_type['rag'])
    
    async def generate_starter_questions(
        self,
        agent_id: str,
        agent_name: str,
        agent_description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        agent_type: str = 'rag',
        llm_provider: Optional[str] = None,
    ) -> List[str]:
        """
        Generate 3 relevant starter questions using LLM analysis.
        
        Args:
            agent_id: The agent's unique identifier
            agent_name: The agent's name
            agent_description: Optional description of the agent's purpose
            system_prompt: Optional system prompt that defines agent behavior
            agent_type: Type of agent ('rag', 'basic', 'custom')
            
        Returns:
            List of 3 starter questions
        """
        try:
            logger.info(f"Generating starter questions for agent: {agent_name} ({agent_id})")
            
            # Get knowledge base summary
            knowledge_summary = await self.get_knowledge_base_summary(agent_id)
            
            logger.info(f"Knowledge base summary: {knowledge_summary}")
            
            # If no knowledge base, return type-based defaults
            if knowledge_summary == "No documents uploaded yet":
                logger.info(f"No knowledge base for agent {agent_id}, using defaults")
                return self.get_default_questions(agent_type)
            
            # Build generation prompt
            generation_prompt = f"""You are an AI assistant that generates helpful starter questions for a chatbot.

Analyze the following information about an AI agent and generate EXACTLY 3 starter questions that users would commonly ask.

AGENT INFORMATION:
- Name: {agent_name}
- Description: {agent_description or 'General AI assistant'}
- Type: {agent_type}
- Knowledge Base: {knowledge_summary}
- System Instructions: {system_prompt[:200] if system_prompt else 'Standard AI assistant'}

REQUIREMENTS FOR STARTER QUESTIONS:
1. Must be directly answerable using the agent's knowledge base
2. Should cover different aspects/topics from the knowledge base
3. Use natural language (how users actually talk)
4. Be specific, not generic
5. Maximum 80 characters per question
6. Each question must end with a question mark
7. Do NOT ask "What can you do?" or similar generic questions

GOOD EXAMPLES (for HR/Leave agent):
1. How many vacation days do employees get?
2. What is the process to apply for leave?
3. Who approves leave requests?

BAD EXAMPLES (too generic):
1. What can you do?
2. Tell me about yourself?
3. What information do you have?

Generate EXACTLY 3 questions in this format:
1. [Specific question about topic A]
2. [Specific question about topic B]  
3. [Specific question about topic C]

Do NOT include any other text, explanations, or formatting."""

            # Generate questions using the configured LLM provider (lightweight model, clean system prompt)
            # Normalize in case an enum value like LLMProviderName.unistack is passed
            provider = str(llm_provider.value if hasattr(llm_provider, "value") else llm_provider or "openai")
            logger.info(f"Using LLM provider '{provider}' with lightweight model for question generation")
            lightweight_model = StarterQuestionsConfig.MODEL_BY_PROVIDER.get(provider)
            llm = LLMClients(provider=provider)
            tenant_id = await agent_db.get_tenant_id_by_agent_id(agent_id)
            result = await llm.generate(
                query=generation_prompt,
                model_name=lightweight_model,
                override_system_prompt=_STARTER_QUESTIONS_SYSTEM_PROMPT,
                tenant_id=tenant_id,
            )
            response_text = result["answer"].strip()
            logger.info(f"LLM response for starter questions: {response_text}")
            

            # Extract questions from response
            questions = self.extract_questions_from_response(response_text)
            
            # Validate: ensure we have exactly 3 questions
            if len(questions) != 3:
                logger.warning(f"Generated {len(questions)} questions instead of 3, using defaults")
                return self.get_default_questions(agent_type)
            
            logger.info(f"✅ Generated starter questions for {agent_name}: {questions}")
            return questions
            
        except Exception as e:
            logger.error(f"Error generating starter questions for agent {agent_id}: {e}", exc_info=True)
            return self.get_default_questions(agent_type)
    
    async def should_regenerate_questions(self, agent_id: str, trigger: str = "add") -> bool:
        """
        Determine if starter questions should be regenerated.
        
        Strategy:
        - On first file/URL: Always generate
        - On additional files/URLs: Regenerate every N additions (e.g., every 3)
        - On removal: Regenerate if significant portion removed (e.g., >30%)
        
        Args:
            agent_id: The agent's ID
            trigger: Type of change ("add" or "remove")
            
        Returns:
            True if questions should be regenerated
        """
        try:
            # Get data source count using data_source utils
            from app.utils.db import data_source as data_source_db
            
            file_count = await data_source_db.get_data_sources_count_by_agent_id(agent_id, status="active")
            
            if file_count == 0:
                return True  # No files, always generate
            
            if file_count == 1:
                return True  # First file, always generate
            
            if trigger == "add":
                # Regenerate every 3 additions to keep questions fresh
                return file_count % 3 == 0
            
            elif trigger == "remove":
                # Always regenerate on removal since questions may reference deleted content
                return True
            
            return False
                
        except Exception as e:
            logger.error(f"Error checking if should regenerate: {e}")
            return True  # Default to regenerating on error
    
    async def smart_generate_starter_questions(
        self,
        agent_id: str,
        agent_name: str,
        agent_description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        agent_type: str = 'rag',
        trigger: str = "add",
        existing_questions: Optional[List[str]] = None,
        llm_provider: Optional[str] = None,
    ) -> Optional[List[str]]:
        """
        Intelligently generate or update starter questions.
        
        Strategy:
        - If no existing questions: Generate fresh
        - If existing questions but significant changes: Regenerate
        - If existing questions but minor changes: Keep existing
        
        Args:
            agent_id: The agent's unique identifier
            agent_name: The agent's name
            agent_description: Optional description
            system_prompt: Optional system prompt
            agent_type: Type of agent
            trigger: What triggered this ("add" or "remove")
            existing_questions: Current starter questions (if any)
            
        Returns:
            List of starter questions or None if no regeneration needed
        """
        try:
            # Check if we should regenerate
            should_regen = await self.should_regenerate_questions(agent_id, trigger)
            
            if not should_regen and existing_questions:
                logger.info(f"Keeping existing starter questions for agent {agent_id} (no significant changes)")
                return None  # Keep existing questions
            
            # Get knowledge base summary
            knowledge_summary = await self.get_knowledge_base_summary(agent_id)
            
            if knowledge_summary == "No documents uploaded yet":
                logger.info(f"No knowledge base for agent {agent_id}, using defaults")
                return self.get_default_questions(agent_type)
            
            # Generate fresh questions
            logger.info(f"Generating fresh starter questions for agent {agent_id} (trigger: {trigger})")
            questions = await self.generate_starter_questions(
                agent_id=agent_id,
                agent_name=agent_name,
                agent_description=agent_description,
                system_prompt=system_prompt,
                agent_type=agent_type,
                llm_provider=llm_provider,
            )
            
            return questions
            
        except Exception as e:
            logger.error(f"Error in smart_generate_starter_questions: {e}", exc_info=True)
            # Fallback: return existing or defaults
            if existing_questions:
                return existing_questions
            return self.get_default_questions(agent_type)
    
    async def update_agent_starter_questions(self, agent_id: str, questions: List[str]) -> None:
        """
        Update the starter questions for an agent in the database.
        
        Args:
            agent_id: The agent's unique identifier
            questions: List of starter questions to save
        """
        try:
            from app.schemas.agent import AgentUpdate
            from app.utils.db import agent as agent_db
            
            agent_update = AgentUpdate(starter_questions=questions)
            await agent_db.update_agent(agent_id, agent_update)
            logger.info(f"Updated starter questions for agent {agent_id}")
            
        except Exception as e:
            logger.error(f"Error updating starter questions for agent {agent_id}: {e}", exc_info=True)
            raise

