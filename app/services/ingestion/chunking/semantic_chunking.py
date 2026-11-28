from typing import List, Dict, Any, Optional


class SemanticChunking:
    def __init__(
        self,
        max_chunk_size: int = 1000
    ):
        self.max_chunk_size = max_chunk_size

    def chunk_text(
        self,
        text: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError(
            "Semantic chunking is not implemented yet."
        )
