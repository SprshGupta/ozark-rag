from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class EmbeddingProviderName(str, Enum):
    openai = "openai"
    bge = "bge"
    unistack = "unistack"


class EmbeddingModelName(str, Enum):
    intellirag_text_embedding_3_small = "intellirag-text-embedding-3-small"
    intellirag_text_embedding_3_large = "intellirag-text-embedding-3-large"
    text_embedding_3_small = "text-embedding-3-small"
    text_embedding_3_large = "text-embedding-3-large"
    text_embedding_ada_002 = "text-embedding-ada-002"
    bge_large_en_v1_5 = "BAAI/bge-large-en-v1.5"


class EmbeddingProvider(BaseModel):
    provider: Optional[EmbeddingProviderName] = Field(None, description="Embedding provider for the agent")
    model: Optional[EmbeddingModelName] = Field(None, description="Model for the embedding provider")


class LLMProviderName(str, Enum):
    openai = "openai"
    meta_llama = "meta-llama"
    unistack = "unistack"


class LLMModelName(str, Enum):
    intellirag_gpt_5_2 = "intellirag-gpt-5.2"
    intellirag_gpt_4o = "intellirag-gpt-4o"
    intellirag_gpt_4o_mini = "intellirag-gpt-4o-mini"
    gpt_5_2 = "gpt-5.2"
    gpt_4_turbo = "gpt-4-turbo"
    gpt_4_1 = "gpt-4.1"
    gpt_4_1_mini = "gpt-4.1-mini"
    gpt_4_1_nano = "gpt-4.1-nano"
    gpt_4o = "gpt-4o"
    gpt_4o_mini = "gpt-4o-mini"
    gpt_3_5_turbo = "gpt-3.5-turbo"
    o1 = "o1"
    o1_preview = "o1-preview"
    o1_mini = "o1-mini"
    o3_mini = "o3-mini"
    o3 = "o3"
    llama_3_3_70b_instruct = "llama-3.3-70b-instruct"
    llama_3_1_405b_instruct = "llama-3.1-405b-instruct"
    llama_3_1_70b_instruct = "llama-3.1-70b-instruct"
    llama_3_1_8b_instruct = "llama-3.1-8b-instruct"
    llama_3_2_90b_instruct = "llama-3.2-90b-instruct"
    llama_3_2_11b_instruct = "llama-3.2-11b-instruct"
    llama_3_2_3b_instruct = "llama-3.2-3b-instruct"
    llama_3_2_1b_instruct = "llama-3.2-1b-instruct"
    llama_3_70b_instruct = "llama-3-70b-instruct"
    llama_3_8b_instruct = "llama-3-8b-instruct"



    

class LLMRoutingFlag(str, Enum):
    true = "true"
    false = "false"
