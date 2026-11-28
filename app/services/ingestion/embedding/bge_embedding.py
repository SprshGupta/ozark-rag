from typing import List, Optional
import asyncio
from sentence_transformers import SentenceTransformer
import torch
from app.utils.logger_utils import logger


class BGEEmbedding:
    """
    BGE embedding provider using SentenceTransformers.

    Default model: BAAI/bge-large-en-v1.5
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        normalize_embeddings: bool = True,
        batch_size: int = 32,
    ):
        if not model_name:
            raise ValueError("model_name must be provided for BGE embeddings")

        self._model = SentenceTransformer(model_name, device='cpu')
        self._model_name = model_name
        self._normalize = normalize_embeddings
        self._batch_size = batch_size
        self._max_tokens = 512

    def _count_tokens(self, text: str) -> int:
        if text is None:
            return 0
        if not isinstance(text, str):
            text = str(text)
        return len(self._model.tokenizer.encode(text))

    def _split_text(self, text: str) -> List[str]:
        tokens = self._model.tokenizer.encode(text)
        if len(tokens) <= self._max_tokens:
            return [text]

        logger.warning(
            "Splitting text for BGE embedding into %d-token chunks (total %d tokens)",
            self._max_tokens,
            len(tokens),
        )
        chunks = []
        for start in range(0, len(tokens), self._max_tokens):
            chunk_tokens = tokens[start:start + self._max_tokens]
            chunks.append(
                self._model.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            )
        return chunks

    def _create_batches(self, texts: List[str]) -> List[List[str]]:
        batches: List[List[str]] = []
        current_batch: List[str] = []

        for text in texts:
            normalized_text = "" if text is None else str(text)
            current_batch.append(normalized_text)
            if len(current_batch) >= self._batch_size:
                batches.append(current_batch)
                current_batch = []

        if current_batch:
            batches.append(current_batch)

        return batches

    def _build_chunk_map(self, texts: List[str]) -> tuple[List[str], List[List[int]]]:
        chunk_texts: List[str] = []
        chunk_map: List[List[int]] = []
        for text in texts:
            normalized_text = "" if text is None else str(text)
            splits = self._split_text(normalized_text)
            index_list = []
            for split in splits:
                index_list.append(len(chunk_texts))
                chunk_texts.append(split)
            chunk_map.append(index_list)
        return chunk_texts, chunk_map


    async def embed_texts(
        self,
        texts: List[str],
        max_concurrency: Optional[int] = None,
        tenant_id: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> tuple[List[List[float]], int]:
        logger.info("=" * 60)

        if not texts:
            logger.warning("No texts provided for BGE embedding")
            return [], 0

        chunk_texts, chunk_map = self._build_chunk_map(texts)

        batches = self._create_batches(chunk_texts)

        if len(batches) == 1:
            logger.info("✓ All texts fit in a single request")
        else:
            logger.info(f"✓ Texts split into {len(batches)} batches")

        total_batches = len(batches)
        batch_embeddings: List[Optional[List[List[float]]]] = [None] * total_batches
        semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        completed_batches = 0
        progress_lock = asyncio.Lock()

        async def _embed_batch(batch_index: int, batch_texts: List[str]) -> None:
            if semaphore:
                async with semaphore:
                    await _run_batch(batch_index, batch_texts)
            else:
                await _run_batch(batch_index, batch_texts)

        async def _run_batch(batch_index: int, batch_texts: List[str]) -> None:
            nonlocal completed_batches

            def _encode():
                return self._model.encode(
                    batch_texts,
                    normalize_embeddings=self._normalize,
                )

            logger.info(
                f"→ Embedding batch {batch_index + 1}/{total_batches} "
                f"({len(batch_texts)} texts)"
            )
            embeddings = await asyncio.to_thread(_encode)
            batch_embeddings[batch_index] = embeddings.tolist()
            async with progress_lock:
                completed_batches += 1
                logger.info(
                    f"✓ Completed batch {completed_batches}/{total_batches}"
                )

        async with asyncio.TaskGroup() as task_group:
            for index, batch in enumerate(batches):
                task_group.create_task(_embed_batch(index, batch))

        ordered_embeddings: List[List[float]] = []
        for embeddings in batch_embeddings:
            if embeddings:
                ordered_embeddings.extend(embeddings)

        merged_embeddings = self._merge_chunk_embeddings(ordered_embeddings, chunk_map)
        if merged_embeddings:
            logger.info(f"✓ Total embeddings generated: {len(merged_embeddings)}")
            logger.info(
                f"✓ Embedding dimension: {len(merged_embeddings[0])}"
            )
            logger.info(
                f"✓ Sample embedding (first 10 values): {merged_embeddings[0][:10]}"
            )
        logger.info("=" * 60)
        return merged_embeddings, total_batches

    def _merge_chunk_embeddings(
        self,
        ordered_embeddings: List[List[float]],
        chunk_map: List[List[int]],
    ) -> List[List[float]]:
        # Merge chunk embeddings back to one vector per original input (mean pooling).
        merged_embeddings: List[List[float]] = []
        for indices in chunk_map:
            vectors = [ordered_embeddings[i] for i in indices]
            if not vectors:
                merged_embeddings.append([])
                continue
            vector_len = len(vectors[0])
            summed = [0.0] * vector_len
            for vec in vectors:
                for idx, value in enumerate(vec):
                    summed[idx] += value
            merged_embeddings.append([value / len(vectors) for value in summed])

        return merged_embeddings

