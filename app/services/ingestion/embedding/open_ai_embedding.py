from typing import List, Optional, Iterable, Dict, Any
import pandas as pd


from typing import List
from openai import OpenAI
import tiktoken
import asyncio
from app.config.config import EmbeddingConfig
from app.utils.base_utils import resolve_api_key
from app.utils.logger_utils import logger

# ===============================
# Model Token Limits (safe values)
# ===============================
MODEL_TOKEN_LIMITS = {
    "text-embedding-3-small": 8192,
    "text-embedding-3-large": 8192,
}


class OpenAIEmbedding:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "text-embedding-3-small",
    ):

        if model_name not in MODEL_TOKEN_LIMITS:
            raise ValueError(f"Unsupported model: {model_name}")

       # api_key may be None when only tenant-specific keys are configured.
        # The key is resolved per-request in embed_texts(tenant_id=...).
        self.client = OpenAI(api_key=api_key) if api_key else None
        self._api_key = api_key
        
        self.model_name = model_name
        self.max_tokens = MODEL_TOKEN_LIMITS[model_name]
        self.encoder = tiktoken.encoding_for_model(model_name)

    def _count_tokens(self, text) -> int:
        if text is None:
            return 0

        if not isinstance(text, str):
            text = str(text)

        return len(self.encoder.encode(text))


    # -------------------------------
    # Create token-aware batches
    # -------------------------------
    def _create_batches(self, texts: List[str]) -> List[List[str]]:
        batches = []
        current_batch = []
        current_tokens = 0

        for text in texts:
            text_tokens = self._count_tokens(text)

            if text_tokens > self.max_tokens:
                raise ValueError(
                    f"Single text exceeds model token limit "
                    f"({text_tokens} > {self.max_tokens})"
                )

            if current_tokens + text_tokens > self.max_tokens:
                batches.append(current_batch)
                current_batch = [text]
                current_tokens = text_tokens
            else:
                current_batch.append(text)
                current_tokens += text_tokens

        if current_batch:
            batches.append(current_batch)

        return batches


    async def embed_texts(
        self,
        texts: List[str],
        max_concurrency: Optional[int] = None,
        tenant_id: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> tuple[List[List[float]], int]:
        logger.info("=" * 60)

        if not texts:
            logger.warning("No texts provided for embedding")
            return [], 0

        # Create batches dynamically
        batches = self._create_batches(texts)

        if len(batches) == 1:
            logger.info("✓ All texts fit in a single request")
        else:
            logger.info(f"✓ Texts split into {len(batches)} batches")

        try:
            batch_embeddings: List[Optional[List[List[float]]]] = [None] * len(batches)
            semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None

            # Resolve the OpenAI client for this tenant.
            # When tenant_id is None, skip resolution and use the already-configured
            # self.client (which subclasses like UniStackEmbedding may have set with a
            # custom base_url). Resolving with tenant_id=None would find the default
            # OPENAI key and create a plain OpenAI client without the proxy base_url.
            if tenant_id is not None:
                resolved_key = resolve_api_key(EmbeddingConfig.Provider.OPENAI, tenant_id=tenant_id)
                if resolved_key and resolved_key != self._api_key:
                    embed_client = OpenAI(api_key=resolved_key)
                elif self.client is not None:
                    embed_client = self.client
                else:
                    raise ValueError(
                        "No OpenAI API key available. "
                        "Create a credential via /api-keys/create or set OPENAI_API_KEY in the environment."
                    )
            elif self.client is not None:
                embed_client = self.client
            else:
                raise ValueError(
                    "No OpenAI API key available. "
                    "Create a credential via /api-keys/create or set OPENAI_API_KEY in the environment."
                )


            async def _embed_batch(batch_index: int, batch_texts: List[str]) -> None:
                if semaphore:
                    async with semaphore:
                        await _run_batch(batch_index, batch_texts)
                else:
                    await _run_batch(batch_index, batch_texts)

            async def _run_batch(batch_index: int, batch_texts: List[str]) -> None:
                logger.info(
                    f"→ Embedding batch {batch_index + 1}/{len(batches)} "
                    f"({len(batch_texts)} texts)"
                )

                def _call_openai():
                    base_url = getattr(getattr(self.client, "_base_url", None), "host", None) or str(getattr(self.client, "_base_url", "openai"))
                    resolved_model = model_name or self.model_name
                    logger.info(
                        f"[EMBED REQUEST] model={resolved_model} | "
                        f"texts={len(batch_texts)} | "
                        f"base_url={base_url}"
                    )
                    return embed_client.embeddings.create(
                        model=resolved_model,
                        input=batch_texts,
                    )

                response = await asyncio.to_thread(_call_openai)
                batch_embeddings[batch_index] = [
                    item.embedding for item in response.data
                ]

            async with asyncio.TaskGroup() as task_group:
                for index, batch in enumerate(batches):
                    task_group.create_task(_embed_batch(index, batch))

            all_embeddings: List[List[float]] = []
            for embeddings in batch_embeddings:
                if embeddings:
                    all_embeddings.extend(embeddings)

            logger.info(f"✓ Total embeddings generated: {len(all_embeddings)}")
            logger.info(f"✓ Embedding dimension: {len(all_embeddings[0])}")
            logger.info(f"✓ Sample embedding (first 10 values): {all_embeddings[0][:10]}")
            logger.info("=" * 60)

            return all_embeddings, len(batches)

        except Exception as e:
            logger.error(f"FATAL ERROR in embed_texts: {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
