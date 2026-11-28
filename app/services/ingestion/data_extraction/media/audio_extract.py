"""
AudioExtractor: Extract text from audio files via speech-to-text transcription.
Handles MP3, WAV, M4A, FLAC, and other audio formats.

Supports:
- Local audio files
- Remote audio URLs
- OpenAI Whisper API for transcription
- Fallback to local Whisper model if needed
- Audio metadata extraction (duration, sample rate, etc.)
"""

from typing import Dict, Any, Optional
from pathlib import Path
import os
import sys
import tempfile
from datetime import datetime, timezone
import httpx
from urllib.parse import urlparse
from app.utils.storage.storage import Storage
import json
import math

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from app.config.config import DataExtractionConfig as config
    from app.utils.base_utils import resolve_api_key
    from app.utils.logger_utils import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    resolve_api_key = None


class AudioExtractor:
    """
    Audio file (.mp3, .wav, .m4a, .flac, etc.) extraction utility for IntelliRAG.
    Converts speech-to-text using OpenAI Whisper API or local Whisper model.
    """

    def __init__(self, use_openai_whisper: bool = True, api_key: Optional[str] = None):
        """
        Initialize AudioExtractor.

        Args:
            use_openai_whisper: If True, use OpenAI Whisper API. If False, use local Whisper model.
            api_key: OpenAI API key. Defaults to config value if not provided.
        """
        self.use_openai_whisper = use_openai_whisper
        self._fallback_api_key = api_key or (config.OPENAI_API_KEY if hasattr(config, 'OPENAI_API_KEY') else None)
        self.supported_formats = ['.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg', '.wma']

        if self.use_openai_whisper:
            logger.info("AudioExtractor initialized with OpenAI Whisper API (key resolved at call time)")

        if not self.use_openai_whisper:
            try:
                import whisper
                self.whisper_model = whisper.load_model("base")  # Can use "tiny", "small", "medium", "large"
                logger.info("AudioExtractor initialized with local Whisper model")
            except ImportError:
                logger.warning("Whisper library not installed. Install with: pip install openai-whisper")
                self.whisper_model = None

    @staticmethod
    def _is_url(path: str) -> bool:
        """Check if the given path is a URL."""
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    @staticmethod
    def _get_audio_format(file_path: str) -> str:
        """Get audio file format from extension."""
        ext = Path(file_path).suffix.lower()
        return ext.lstrip('.')

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        suffix = Path(urlparse(url).path).suffix.lower() or '.mp3'
        return await Storage.download_to_temp(url, suffix=suffix, temp_dir=temp_dir, timeout=60.0)

    async def _compress_audio(self, file_path: str) -> str:
        """
        Compress audio file to reduce file size for Whisper API (25MB limit).
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Path to compressed audio file
        """
        try:
            import subprocess
            
            file_size_mb = os.path.getsize(file_path) / 1024 / 1024
            
            # If already small, no need to compress
            if file_size_mb < 20:
                logger.info(f"Audio file is already small ({file_size_mb:.2f}MB), no compression needed")
                return file_path
            
            logger.info(f"Compressing audio file ({file_size_mb:.2f}MB) to fit within 25MB limit")
            
            # Create compressed audio file
            compressed_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
            compressed_path = compressed_file.name
            compressed_file.close()
            
            # Use ffmpeg to compress audio
            cmd = [
                'ffmpeg',
                '-i', file_path,
                '-acodec', 'libmp3lame',  # MP3 codec
                '-ab', '32k',  # Low bitrate (32kbps for speech)
                '-ar', '16000',  # Sample rate (16kHz for speech)
                '-ac', '1',  # Mono
                '-y',  # Overwrite
                compressed_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise Exception(f"ffmpeg compression failed: {result.stderr}")
            
            compressed_size_mb = os.path.getsize(compressed_path) / 1024 / 1024
            logger.info(f"Audio compressed: {file_size_mb:.2f}MB → {compressed_size_mb:.2f}MB")
            return compressed_path
            
        except Exception as e:
            logger.error(f"Audio compression failed: {str(e)}")
            raise

    async def _split_audio_into_chunks(self, audio_path: str, chunk_duration_minutes: int = 10) -> list:
        """
        Split audio file into smaller chunks to fit within 25MB limit.
        
        Args:
            audio_path: Path to audio file
            chunk_duration_minutes: Duration of each chunk in minutes (default: 10 minutes)
            
        Returns:
            List of paths to audio chunk files
        """
        try:
            from pydub import AudioSegment
            
            logger.info(f"Splitting audio into {chunk_duration_minutes}-minute chunks: {audio_path}")
            
            # Load audio and get duration
            audio = AudioSegment.from_file(audio_path)
            duration_ms = len(audio)
            duration_minutes = duration_ms / 60000
            
            chunk_duration_ms = chunk_duration_minutes * 60 * 1000
            num_chunks = math.ceil(duration_minutes / chunk_duration_minutes)
            
            if num_chunks == 1:
                logger.info("Audio is small enough, no splitting needed")
                return [audio_path]
            
            chunk_paths = []
            for i in range(num_chunks):
                start_ms = i * chunk_duration_ms
                end_ms = min((i + 1) * chunk_duration_ms, duration_ms)
                
                chunk = audio[start_ms:end_ms]
                
                chunk_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                chunk_path = chunk_file.name
                chunk_file.close()
                
                chunk.export(chunk_path, format="mp3", bitrate="32k")
                chunk_paths.append(chunk_path)
                
                chunk_size_mb = os.path.getsize(chunk_path) / 1024 / 1024
                logger.info(f"Created audio chunk {i+1}/{num_chunks}: {chunk_size_mb:.2f}MB")
            
            logger.info(f"Audio split into {num_chunks} chunks")
            return chunk_paths
            
        except ImportError:
            logger.error("pydub library not installed. Install with: pip install pydub")
            raise
        except Exception as e:
            logger.error(f"Failed to split audio: {str(e)}")
            raise

    async def _transcribe_with_openai(self, file_path: str, tenant_id: Optional[str] = None) -> str:
        """
        Transcribe audio using OpenAI Whisper API.
        Handles files larger than 25MB by compressing or splitting them into chunks.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Transcribed text
        """
        try:
            from openai import OpenAI

            api_key = (
                (resolve_api_key("openai", tenant_id=tenant_id) if resolve_api_key else None)
                or self._fallback_api_key
            )
            if not api_key:
                raise ValueError("OpenAI API key not configured for audio transcription")
            client = OpenAI(api_key=api_key)
            file_size_mb = os.path.getsize(file_path) / 1024 / 1024

            logger.info(f"Transcribing audio with OpenAI Whisper API: {file_path} (size: {file_size_mb:.2f}MB)")
            
            # First, try to compress if file is large
            audio_to_transcribe = file_path
            compressed_path = None
            
            if file_size_mb > 20:
                try:
                    compressed_path = await self._compress_audio(file_path)
                    audio_to_transcribe = compressed_path
                    file_size_mb = os.path.getsize(audio_to_transcribe) / 1024 / 1024
                except Exception as e:
                    logger.warning(f"Compression failed: {str(e)}. Attempting chunking instead.")
            
            # If still over 25MB, split into chunks
            if file_size_mb > 25:
                logger.info(f"Audio file exceeds 25MB limit ({file_size_mb:.2f}MB). Splitting into chunks...")
                chunk_paths = await self._split_audio_into_chunks(audio_to_transcribe, chunk_duration_minutes=10)
                
                transcripts = []
                for i, chunk_path in enumerate(chunk_paths):
                    try:
                        logger.info(f"Transcribing chunk {i+1}/{len(chunk_paths)}...")
                        with open(chunk_path, 'rb') as chunk_file:
                            transcript = client.audio.transcriptions.create(
                                model="whisper-1",
                                file=chunk_file,
                                language=None,  # Auto-detect language
                                response_format="text"
                            )
                        transcripts.append(transcript)
                        logger.info(f"Chunk {i+1} transcribed: {len(transcript)} characters")
                    except Exception as e:
                        logger.error(f"Failed to transcribe chunk {i+1}: {str(e)}")
                        raise
                    finally:
                        # Clean up chunk file
                        if os.path.exists(chunk_path):
                            try:
                                os.unlink(chunk_path)
                            except Exception:
                                pass
                
                # Combine all transcripts
                transcribed_text = " ".join(transcripts)
                logger.info(f"All chunks transcribed. Total text length: {len(transcribed_text)}")
            else:
                # File is small enough, transcribe directly
                with open(audio_to_transcribe, 'rb') as audio_file:
                    transcript = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file,
                        language=None,  # Auto-detect language
                        response_format="text"
                    )
                transcribed_text = transcript
                logger.info(f"OpenAI transcription completed. Text length: {len(transcribed_text)}")
            
            return transcribed_text
            
        except Exception as e:
            logger.error(f"OpenAI Whisper API transcription failed: {str(e)}")
            raise
        finally:
            # Clean up compressed file if created
            if compressed_path and os.path.exists(compressed_path):
                try:
                    os.unlink(compressed_path)
                    logger.info(f"Cleaned up compressed audio file: {compressed_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up compressed file: {str(e)}")

    async def _transcribe_with_local_whisper(self, file_path: str) -> str:
        """
        Transcribe audio using local Whisper model.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Transcribed text
        """
        try:
            if not self.whisper_model:
                raise Exception("Local Whisper model not initialized. Install with: pip install openai-whisper")
            
            logger.info(f"Transcribing audio with local Whisper model: {file_path}")
            
            result = self.whisper_model.transcribe(
                file_path,
                language=None,  # Auto-detect language
                verbose=False
            )
            
            transcript = result.get('text', '')
            logger.info(f"Local Whisper transcription completed. Text length: {len(transcript)}")
            return transcript
            
        except Exception as e:
            logger.error(f"Local Whisper transcription failed: {str(e)}")
            raise

    async def _extract_audio_metadata(self, file_path: str) -> Dict[str, Any]:
        """
        Extract audio metadata (duration, sample rate, etc.).
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Dictionary containing audio metadata
        """
        metadata = {}
        try:
            # Try using librosa for audio analysis
            try:
                import librosa
                
                y, sr = librosa.load(file_path, sr=None)
                duration = librosa.get_duration(y=y, sr=sr)
                
                metadata['duration_seconds'] = round(duration, 2)
                metadata['sample_rate'] = int(sr)
                metadata['audio_frames'] = len(y)
                
                logger.info(f"Audio metadata extracted: {metadata}")
            except ImportError:
                logger.info("librosa not installed. Some audio metadata won't be extracted.")
                metadata['note'] = 'librosa not available for detailed audio analysis'
        except Exception as e:
            logger.warning(f"Failed to extract audio metadata: {str(e)}")
            metadata['metadata_extraction_error'] = str(e)
        
        return metadata

    async def process_file(self, file_path: str, tenant_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """
        Main async entry point for audio file extraction.
        Handles both local files and URLs.

        Args:
            file_path: Local path to the audio file or URL.
            **kwargs: Extraction parameters (language, speaker_diarization, etc.)

        Returns:
            Dict containing:
                - text: Transcribed text content
                - metadata: Audio file stats and transcription metadata
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        logger.info(f"Processing audio file: {file_path}")

        temp_file_path = None
        try:
            # If it's a URL, download to temporary file
            if self._is_url(file_path):
                logger.info(f"Detected URL, downloading from: {file_path}")
                temp_file_path = await self._download_file(file_path)
                logger.info(f"Downloaded to temporary file: {temp_file_path}")
                file_to_process = temp_file_path
            else:
                file_to_process = file_path

            # Verify file exists
            if not os.path.exists(file_to_process):
                return {
                    "error": f"File not found: {file_to_process}",
                    "status": 404,
                    "text": "",
                    "metadata": None
                }

            # Get audio format
            audio_format = self._get_audio_format(file_to_process)
            
            # Verify it's a supported audio format
            if f".{audio_format}" not in self.supported_formats:
                return {
                    "error": f"Unsupported audio format: {audio_format}. Supported: {', '.join(self.supported_formats)}",
                    "status": 400,
                    "text": "",
                    "metadata": None
                }

            # Extract audio metadata
            audio_metadata = await self._extract_audio_metadata(file_to_process)

            # Transcribe audio
            if self.use_openai_whisper:
                try:
                    transcribed_text = await self._transcribe_with_openai(file_to_process, tenant_id=tenant_id)
                except Exception as e:
                    logger.warning(f"OpenAI transcription failed: {str(e)}. Falling back to local Whisper.")
                    if self.whisper_model:
                        transcribed_text = await self._transcribe_with_local_whisper(file_to_process)
                    else:
                        raise Exception("Both OpenAI and local Whisper transcription failed.")
            else:
                transcribed_text = await self._transcribe_with_local_whisper(file_to_process)

            # Print the extracted text for verification before embedding
            logger.info("\n" + "="*70)
            logger.info("🎵 AUDIO CONTENT TO BE EMBEDDED")
            logger.info("="*70)
            logger.info(f"Source: {file_path}")
            logger.info(f"Format: {audio_format}")
            logger.info("-"*70)
            logger.info("📝 TRANSCRIBED TEXT:")
            logger.info("-"*70)
            logger.info(transcribed_text)
            logger.info("-"*70)
            logger.info(f"Total characters: {len(transcribed_text)}")
            logger.info("="*70 + "\n")

            # Build metadata
            metadata = {
                'source': file_path,
                'file_format': audio_format,
                'transcribed_text_length': len(transcribed_text),
                'audio_metadata': audio_metadata,
                'transcription_method': 'openai_whisper' if self.use_openai_whisper else 'local_whisper',
                'transcription_timestamp': datetime.now(timezone.utc).isoformat()
            }

            return {
                "text": transcribed_text,
                "metadata": metadata,
                "status": 200
            }

        except Exception as e:
            logger.error(f"Audio extraction failed: {str(e)}", exc_info=True)
            return {
                "error": str(e),
                "status": 500,
                "text": "",
                "metadata": None
            }
        finally:
            # Clean up temporary file if downloaded
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary file: {temp_file_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file {temp_file_path}: {str(e)}")

    async def extract(self, file_path: str, original_source: str = None, **kwargs) -> Dict[str, Any]:
        """
        Wrapper for process_file for consistency with other extractors.
        
        Args:
            file_path: Path to audio file
            original_source: Original source URL (if downloaded from URL)
            **kwargs: Additional extraction parameters
            
        Returns:
            Dictionary with extraction results
        """
        return await self.process_file(file_path, **kwargs)
