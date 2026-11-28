"""
Initialization classes for IntelliRAG services.
Handles setup of ingestion and search pipeline dependencies.
"""

from fastapi import FastAPI
from app.services.ingestion.embedding.embedding import Embedding
from app.services.ingestion.vector_store.vector_store import VectorStore
from app.services.ingestion.data_extraction.data_extraction import DataExtractor
from app.services.ingestion.chunking.chunking import Chunking
from app.services.search.retriever.retriever import Retriever
from app.services.search.query_normalizer.query_normalizer import QueryNormalizer
from app.services.search.re_rank.reranker import ReRanker
from app.services.search.post_processer.post_processor import PostProcessor
from app.services.search.response_generator.response_generator import ResponseGenerator
from app.services.search.response_generator.llm_response_generator import LLMResponseGenerator
from app.services.search.response_generator.llm_streaming_response_generator import LLMStreamingHandler


class IngestionInitializer:
    """
    Initializes ingestion-only dependencies on FastAPI app state.
    
    Sets up app.state.ingestion with ingestion-specific components.
    Assumes shared components (embedding, vector_store) are already initialized at app.state level.
    
    Responsibilities:
    - Initialize data extractors (PDF, Audio, Video, etc.)
    - Initialize chunking strategies (Fixed, Semantic, Recursive)
    """

    @staticmethod
    def initialize(app: FastAPI) -> None:
        """
        Initialize all ingestion-only services.
        
        Assumes:
        - app.state.embedding is initialized (at top-level)
        - app.state.vector_store is initialized (at top-level)
        
        Args:
            app: FastAPI application instance
        """
        # Create ingestion namespace
        app.state.ingestion = {}
        
        # Ingestion-only components
        app.state.ingestion['data_extractor'] = DataExtractor()
        app.state.ingestion['chunking'] = Chunking()


class SearchInitializer:
    """
    Initializes search-related dependencies on FastAPI app state.
    
    Sets up app.state.search with search-specific components.
    Accesses shared components from app.state (embedding, vector_store).
    
    Responsibilities:
    - Initialize query normalizer (query understanding/rewriting)
    - Initialize reranker (candidate reranking)
    - Initialize post-processor (response validation/formatting)
    - Initialize response generators (LLM-based answer generation)
    
    Dependencies:
    - Requires app.state.embedding to be initialized (at top-level)
    - Requires app.state.vector_store to be initialized (at top-level)
    - Requires app.state.llm_client to be initialized (at top-level)
    """

    @staticmethod
    def initialize(app: FastAPI) -> None:
        """
        Initialize all search-related services.
        
        Assumes:
        - app.state.embedding is initialized (from main.py)
        - app.state.vector_store is initialized (from main.py)
        - app.state.llm_client is initialized (from main.py)
        
        Args:
            app: FastAPI application instance
        """
        # Create search namespace
        app.state.search = {}
        
        # Search-only components
        app.state.search['query_normalizer'] = QueryNormalizer()
        app.state.search['reranker'] = ReRanker()
        app.state.search['post_processor'] = PostProcessor()

        # Initialize retriever (depends on shared top-level components)
        app.state.search['retriever'] = Retriever(
            vector_store=app.state.vector_store,
            embedding_manager=app.state.embedding,
        )

        # Initialize response generation (depends on llm_client)
        query_answer_generator = LLMResponseGenerator(
            llm_client=app.state.llm_client
        )
        query_answer_generator_streaming = LLMStreamingHandler(
            llm_client=app.state.llm_client
        )
        app.state.search['response_generator'] = ResponseGenerator(
            llm_generator=query_answer_generator,
            llm_streamer=query_answer_generator_streaming,
        )
