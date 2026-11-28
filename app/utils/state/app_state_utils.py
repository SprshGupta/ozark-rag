# app/dependencies.py
from fastapi import Request

# SHARED components (top-level)
def get_embedding_generator(request: Request):
    return request.app.state.embedding

def get_vector_store(request: Request):
    return request.app.state.vector_store

# INGESTION components
def get_data_extractor(request: Request):
    return request.app.state.ingestion['data_extractor']

def get_chunking(request: Request):
    return request.app.state.ingestion['chunking']

# SEARCH components
def get_retriever(request: Request):
    return request.app.state.search['retriever']

def get_query_normalizer(request: Request):
    return request.app.state.search['query_normalizer']

def get_reranker(request: Request):
    return request.app.state.search['reranker']

def get_response_generator(request: Request):
    return request.app.state.search['response_generator']

def get_post_processor(request: Request):
    return request.app.state.search['post_processor']

# LLM client (top-level)
def get_llm_client(request: Request):
    return request.app.state.llm_client
