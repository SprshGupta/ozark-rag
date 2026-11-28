"""
Media extraction: class + initialization wiring.

This module owns the concrete media extractor facade (`MediaDataExtractor`)
and a small helper to attach it onto `app.state`, similar to how `ingestion_init`
and `search_init` work.
"""

from typing import Any, Dict, Optional

from fastapi import FastAPI
from app.utils.logger_utils import logger

from .audio_extract import AudioExtractor
from .video_extract import VideoExtractor


class MediaDataExtractor:
    """
    Extractor wrapper for media sources (audio/video).
    """

    def __init__(
        self,
        audio_extractor: Optional[AudioExtractor] = None,
        video_extractor: Optional[VideoExtractor] = None,
    ):
        self.audio = audio_extractor or AudioExtractor()
        self.video = video_extractor or VideoExtractor()

    async def extract_audio(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls AudioExtractor.process_file(...)
        Handles MP3, WAV, M4A, FLAC, and other audio formats.
        Transcribes audio to text using OpenAI Whisper or local Whisper model.
        """
        logger.info("Delegating to AudioExtractor...")
        return await self.audio.process_file(*args, **kwargs)

    async def extract_video(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls VideoExtractor.process_file(...)
        Handles MP4, AVI, MOV, MKV, FLV, WMV, WEBM, and other video formats.
        Extracts audio from video and transcribes to text using OpenAI Whisper or local Whisper model.
        """
        logger.info("Delegating to VideoExtractor...")
        return await self.video.process_file(*args, **kwargs)


def init_media_extraction_state(app: FastAPI) -> None:
    """
    Initialize media extraction dependencies on `app.state`.

    Creates:
    - `app.state.media_data_extractor`
    """
    app.state.media_data_extractor = MediaDataExtractor()

