from typing import List, Dict, Any, Optional
import re
from datetime import datetime


class FixedSizeChunking:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(
        self,
        text: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if not text or not text.strip():
            return []

        chunks = []
        paragraphs = text.split("\n\n")

        current_chunk = ""
        current_length = 0

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            para_length = len(paragraph)

            if para_length > self.chunk_size:
                sentences = self._split_sentences(paragraph)

                for sentence in sentences:
                    sent_length = len(sentence)

                    if current_length + sent_length > self.chunk_size:
                        if current_chunk:
                            chunks.append(
                                self._create_chunk(
                                    text=current_chunk,
                                    chunk_index=len(chunks),
                                    source=source,
                                    metadata=metadata
                                )
                            )

                        overlap_text = self._get_overlap(
                            current_chunk, self.chunk_overlap
                        )
                        current_chunk = overlap_text + sentence
                        current_length = len(current_chunk)
                    else:
                        separator = " " if current_chunk else ""
                        current_chunk += separator + sentence
                        current_length += len(separator) + sent_length
            else:
                if current_length + para_length > self.chunk_size:
                    if current_chunk:
                        chunks.append(
                            self._create_chunk(
                                text=current_chunk,
                                chunk_index=len(chunks),
                                source=source,
                                metadata=metadata
                            )
                        )

                    overlap_text = self._get_overlap(
                        current_chunk, self.chunk_overlap
                    )
                    current_chunk = overlap_text + paragraph
                    current_length = len(current_chunk)
                else:
                    separator = "\n\n" if current_chunk else ""
                    current_chunk += separator + paragraph
                    current_length += len(separator) + para_length

        if current_chunk:
            chunks.append(
                self._create_chunk(
                    text=current_chunk,
                    chunk_index=len(chunks),
                    source=source,
                    metadata=metadata
                )
            )

        return chunks

    def simple_chunk_text(self, text: str) -> List[str]:
        chunks = self.chunk_text(text)
        return [chunk["text"] for chunk in chunks]

    def _create_chunk(
        self,
        text: str,
        chunk_index: int,
        source: Optional[str],
        metadata: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        chunk = {
            "text": text.strip(),
            "metadata": {
                "chunk_index": chunk_index,
                "chunk_size": len(text),
                "created_at": datetime.now().isoformat()
            }
        }

        if source:
            chunk["metadata"]["source"] = source

        if metadata:
            chunk["metadata"].update(metadata)

        return chunk

    def _get_overlap(self, text: str, overlap_size: int) -> str:
        if len(text) <= overlap_size:
            return text

        overlap_text = text[-overlap_size:]

        for delimiter in [". ", "? ", "! "]:
            last_pos = overlap_text.rfind(delimiter)
            if last_pos != -1:
                return overlap_text[last_pos + 2:]

        return overlap_text

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]
