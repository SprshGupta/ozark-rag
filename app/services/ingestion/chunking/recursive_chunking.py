from typing import List, Dict, Any, Optional
from datetime import datetime
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RecursiveChunking:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        encoding_name: str = "cl100k_base"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding_name

        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=self.encoding_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

    async def chunk_text(
        self,
        text: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if not text or not text.strip():
            return []

        raw_chunks = self.text_splitter.split_text(text)
        chunks: List[Dict[str, Any]] = []

        for idx, chunk_text in enumerate(raw_chunks):
            chunk = {
                "text": chunk_text.strip(),
                "metadata": {
                    "chunk_index": idx,
                    "chunk_size": len(chunk_text),
                    "created_at": datetime.now().isoformat()
                }
            }

            if source:
                chunk["metadata"]["source"] = source

            if metadata:
                chunk["metadata"].update(metadata)

            chunks.append(chunk)

        return chunks