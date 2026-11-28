"""
LLM-based reranker that evaluates relevance + source diversity.

Given a list of candidate documents retrieved from the vector store, this
module calls an LLM to select the best N results that are:
  - Highly relevant to the query
  - Diverse across source documents (max 2 chunks per source by default)
"""
import asyncio
import json
import os
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

_RERANK_PROMPT_TEMPLATE = """You are an expert relevance judge for a retrieval-augmented generation system.

Given a user query and a list of candidate document chunks, select the {top_n} most relevant chunks.

Rules:
1. Rank by relevance to the query — the most directly useful chunks come first.
2. Ensure diversity: include at most {max_per_source} chunks from the same source document.
3. Return ONLY a valid JSON array of the selected zero-based indices in ranked order (best first).
   Example: [2, 0, 5, 1, 7]

User query:
{query}

Candidate chunks (index | source | preview):
{candidates}

Respond with ONLY the JSON array. No explanation."""


async def llm_rerank_and_diversify(
    query: str,
    documents: List[Dict],
    top_n: int = 5,
    max_per_source: int = 3,
    tenant_id: Optional[str] = None,
) -> List[Dict]:
    """
    Use an LLM to rerank `documents` for relevance to `query` while enforcing
    source diversity, then return the top `top_n` documents in ranked order.

    Falls back to returning the first `top_n` documents if the LLM call fails.
    """
    if len(documents) <= top_n:
        return documents

    # Build a concise candidate list for the prompt
    candidate_lines = []
    for i, doc in enumerate(documents):
        source = doc.get("metadata", {}).get("source", "Unknown")
        # Use just the filename portion for brevity
        source_label = source.split("/")[-1] if "/" in source else source
        preview = doc.get("content", "")[:300].replace("\n", " ")
        candidate_lines.append(f"{i} | {source_label} | {preview}")

    candidates_text = "\n".join(candidate_lines)
    prompt = _RERANK_PROMPT_TEMPLATE.format(
        top_n=top_n,
        max_per_source=max_per_source,
        query=query,
        candidates=candidates_text,
    )

    try:
        from openai import OpenAI
        from app.utils.base_utils import resolve_api_key
        from app.config.config import LLMConfig

        api_key = resolve_api_key(LLMConfig.Provider.OPENAI, tenant_id=tenant_id) or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        client = OpenAI(api_key=api_key)

        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=128,
        )

        raw = response.choices[0].message.content.strip()
        selected_indices: List[int] = json.loads(raw)

        if not isinstance(selected_indices, list):
            raise ValueError("LLM did not return a list")

        # Validate and clamp indices
        valid_indices = [
            int(idx) for idx in selected_indices
            if isinstance(idx, (int, float)) and 0 <= int(idx) < len(documents)
        ]

        # Enforce diversity cap (belt-and-suspenders in case LLM ignored the rule)
        source_counts: Dict[str, int] = {}
        final_indices: List[int] = []
        for idx in valid_indices:
            src = documents[idx].get("metadata", {}).get("source", "Unknown")
            count = source_counts.get(src, 0)
            if count < max_per_source:
                final_indices.append(idx)
                source_counts[src] = count + 1
            if len(final_indices) == top_n:
                break

        # If diversity enforcement left us short, fill from remaining candidates
        if len(final_indices) < top_n:
            used = set(final_indices)
            for i, doc in enumerate(documents):
                if i in used:
                    continue
                src = doc.get("metadata", {}).get("source", "Unknown")
                if source_counts.get(src, 0) < max_per_source:
                    final_indices.append(i)
                    source_counts[src] = source_counts.get(src, 0) + 1
                if len(final_indices) == top_n:
                    break

        logger.info(f"[LLM_RERANKER] Selected indices {final_indices} from {len(documents)} candidates")
        return [documents[i] for i in final_indices]

    except Exception as e:
        logger.warning(f"[LLM_RERANKER] Reranking failed ({e}), falling back to top-{top_n} by vector score")
        return documents[:top_n]
