from typing import Optional

from .post_processor_simple import SimplePostProcessor


class PostProcessor:
    """Facade that wraps the PostProcessor implementation.

    Keeps the wiring small and test-friendly.
    """

    def __init__(self, processor: Optional[SimplePostProcessor] = None):
        self._processor = processor or SimplePostProcessor()

    async def process(self, answer: str, chunks: list):
        return await self._processor.process(answer, chunks)