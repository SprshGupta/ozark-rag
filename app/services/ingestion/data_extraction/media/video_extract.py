"""
VideoExtractor: Extract text from video files via speech-to-text transcription.
Handles MP4, AVI, MOV, MKV, FLV, and other video formats.

Supports:
- Local video files
- Remote video URLs
- OpenAI Whisper API for transcription
- Fallback to local Whisper model if needed
- Video metadata extraction (duration, resolution, frame rate, etc.)
- Frame extraction and OCR (optional)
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


class VideoExtractor:
    """
    Video file (.mp4, .avi, .mov, .mkv, .flv, etc.) extraction utility for IntelliRAG.
    Extracts audio from video and converts speech-to-text using OpenAI Whisper API or local Whisper model.
    """

    def __init__(self, use_openai_whisper: bool = True, api_key: Optional[str] = None):
        """
        Initialize VideoExtractor.

        Args:
            use_openai_whisper: If True, use OpenAI Whisper API. If False, use local Whisper model.
            api_key: OpenAI API key. Defaults to config value if not provided.
        """
        self.use_openai_whisper = use_openai_whisper
        self._fallback_api_key = api_key or (config.OPENAI_API_KEY if hasattr(config, 'OPENAI_API_KEY') else None)
        self.supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.m4v', '.3gp']

        if self.use_openai_whisper:
            logger.info("VideoExtractor initialized with OpenAI Whisper API (key resolved at call time)")

        if not self.use_openai_whisper:
            try:
                import whisper
                self.whisper_model = whisper.load_model("base")  # Can use "tiny", "small", "medium", "large"
                logger.info("VideoExtractor initialized with local Whisper model")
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
    def _get_video_format(file_path: str) -> str:
        """Get video file format from extension."""
        ext = Path(file_path).suffix.lower()
        return ext.lstrip('.')

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        suffix = Path(urlparse(url).path).suffix.lower() or '.mp4'
        return await Storage.download_to_temp(url, suffix=suffix, temp_dir=temp_dir, timeout=300.0)

    async def _check_audio_stream_exists(self, video_path: str) -> bool:
        """
        Check if video file has an audio stream using ffprobe.
        
        Args:
            video_path: Path to video file
            
        Returns:
            True if audio stream exists, False otherwise
        """
        try:
            import subprocess
            
            # Use ffprobe to check for audio stream
            cmd = [
                'ffprobe',
                '-select_streams', 'a:0',  # Select audio stream
                '-show_entries', 'stream=codec_type',
                '-of', 'csv=p=0',
                video_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            
            # If output contains 'audio', then audio stream exists
            has_audio = 'audio' in result.stdout.lower()
            logger.info(f"Audio stream check: {'Found' if has_audio else 'Not found'}")
            return has_audio
            
        except Exception as e:
            logger.warning(f"Could not check audio stream: {str(e)}. Assuming audio exists.")
            return True  # Assume audio exists if we can't check

    async def _extract_audio_from_video(self, video_path: str, compress: bool = True) -> Optional[str]:
        """
        Extract audio from video file using ffmpeg.
        
        Args:
            video_path: Path to video file
            compress: If True, uses lower bitrate to reduce file size
            
        Returns:
            Path to extracted audio file (wav or mp3), or None if no audio stream
        """
        try:
            import subprocess
            
            # First check if audio stream exists
            has_audio = await self._check_audio_stream_exists(video_path)
            if not has_audio:
                logger.warning("Video has no audio stream. Skipping audio extraction.")
                return None
            
            # Create temporary audio file
            suffix = '.mp3' if compress else '.wav'
            audio_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            audio_path = audio_file.name
            audio_file.close()
            
            # Use ffmpeg to extract audio
            logger.info(f"Extracting audio from video: {video_path} (compress={compress})")
            
            # For compressed audio (stays under 25MB limit)
            if compress:
                cmd = [
                    'ffmpeg',
                    '-i', video_path,
                    '-vn',  # No video
                    '-acodec', 'libmp3lame',  # MP3 codec
                    '-ab', '32k',  # Lower bitrate (32k instead of 192k) - much more compatible with Whisper
                    '-ar', '16000',  # Sample rate (16kHz for speech)
                    '-ac', '1',  # Mono
                    '-y',  # Overwrite output file
                    audio_path
                ]
            else:
                cmd = [
                    'ffmpeg',
                    '-i', video_path,
                    '-vn',  # No video
                    '-acodec', 'pcm_s16le',  # PCM codec
                    '-ar', '16000',  # Sample rate (16kHz for speech)
                    '-ac', '1',  # Mono
                    '-y',  # Overwrite output file
                    audio_path
                ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise Exception(f"ffmpeg error: {result.stderr}")
            
            file_size_mb = os.path.getsize(audio_path) / 1024 / 1024
            logger.info(f"Audio extracted successfully to: {audio_path} (size: {file_size_mb:.2f}MB)")
            return audio_path
            
        except Exception as e:
            logger.error(f"Failed to extract audio from video: {str(e)}")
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
            import subprocess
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

    async def _transcribe_with_openai(self, audio_path: str, tenant_id: Optional[str] = None) -> str:
        """
        Transcribe audio using OpenAI Whisper API.
        Handles files larger than 25MB by splitting them into chunks.
        
        Args:
            audio_path: Path to audio file
            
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
                raise ValueError("OpenAI API key not configured for video transcription")
            client = OpenAI(api_key=api_key)
            file_size_mb = os.path.getsize(audio_path) / 1024 / 1024

            logger.info(f"Transcribing audio with OpenAI Whisper API: {audio_path} (size: {file_size_mb:.2f}MB)")
            
            # Check if file exceeds 25MB limit
            if file_size_mb > 25:
                logger.info(f"Audio file exceeds 25MB limit ({file_size_mb:.2f}MB). Splitting into chunks...")
                chunk_paths = await self._split_audio_into_chunks(audio_path, chunk_duration_minutes=10)
                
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
                with open(audio_path, 'rb') as audio_file:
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

    async def _transcribe_with_local_whisper(self, audio_path: str) -> str:
        """
        Transcribe audio using local Whisper model.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Transcribed text
        """
        try:
            if not self.whisper_model:
                raise Exception("Local Whisper model not initialized. Install with: pip install openai-whisper")
            
            logger.info(f"Transcribing audio with local Whisper model: {audio_path}")
            
            result = self.whisper_model.transcribe(
                audio_path,
                language=None,  # Auto-detect language
                verbose=False
            )
            
            transcript = result.get('text', '')
            logger.info(f"Local Whisper transcription completed. Text length: {len(transcript)}")
            return transcript
            
        except Exception as e:
            logger.error(f"Local Whisper transcription failed: {str(e)}")
            raise

    async def _extract_video_metadata(self, file_path: str) -> Dict[str, Any]:
        """
        Extract video metadata (duration, resolution, frame rate, etc.).
        
        Args:
            file_path: Path to video file
            
        Returns:
            Dictionary containing video metadata
        """
        metadata = {}
        try:
            # Try using cv2 (OpenCV) for video analysis
            try:
                import cv2
                
                cap = cv2.VideoCapture(file_path)
                
                if cap.isOpened():
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    duration = frame_count / fps if fps > 0 else 0
                    
                    metadata['duration_seconds'] = round(duration, 2)
                    metadata['frame_rate'] = round(fps, 2)
                    metadata['resolution'] = f"{width}x{height}"
                    metadata['total_frames'] = frame_count
                    
                    cap.release()
                    logger.info(f"Video metadata extracted: {metadata}")
                else:
                    metadata['note'] = 'Could not open video file'
            except ImportError:
                logger.error("opencv-python not installed. Install with: pip install opencv-python")
                metadata['note'] = 'opencv-python not available for detailed video analysis'
        except Exception as e:
            logger.warning(f"Failed to extract video metadata: {str(e)}")
            metadata['metadata_extraction_error'] = str(e)
        
        return metadata

    async def _extract_frames_from_video(self, video_path: str, num_frames: int = 5) -> list:
        """
        STEP 1: Extract key frames from video for visual analysis.
        Takes snapshots at regular intervals throughout the video.
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract (default: 5)
            
        Returns:
            List of paths to extracted frame images (PNG format)
        """
        try:
            import cv2
            
            logger.info(f"STEP 1: Extracting {num_frames} frames from video: {video_path}")
            
            # Open video file
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                logger.error("Could not open video file")
                return []
            
            # Get total frames in video
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                logger.error("Video has no frames")
                cap.release()
                return []
            
            # Calculate which frames to extract (spread throughout video)
            frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
            frame_paths = []
            
            logger.info(f"Video has {total_frames} total frames. Extracting at positions: {frame_indices}")
            
            # Extract each frame
            for idx, frame_num in enumerate(frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                
                if ret:
                    # Save frame as PNG image
                    frame_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                    frame_path = frame_file.name
                    frame_file.close()
                    
                    cv2.imwrite(frame_path, frame)
                    frame_paths.append(frame_path)
                    logger.info(f"  ✓ Frame {idx+1}: Extracted frame #{frame_num}")
                else:
                    logger.warning(f"  ✗ Frame {idx+1}: Could not read frame #{frame_num}")
            
            cap.release()
            logger.info(f"STEP 1 COMPLETE: Extracted {len(frame_paths)}/{num_frames} frames")
            return frame_paths
            
        except ImportError:
            logger.error("opencv-python not installed. Install with: pip install opencv-python")
            return []
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            return []

    async def _analyze_frames_with_vision(self, frame_paths: list, tenant_id: Optional[str] = None) -> str:
        """
        STEP 2: Send extracted frames to OpenAI Vision API for analysis.
        AI will describe what it sees in each frame.
        
        Args:
            frame_paths: List of paths to frame PNG images
            
        Returns:
            Combined description of all frames (or empty string if failed)
        """
        if not frame_paths:
            logger.warning("No frames provided for vision analysis")
            return ""
        
        try:
            import base64
            from openai import OpenAI

            api_key = (
                (resolve_api_key("openai", tenant_id=tenant_id) if resolve_api_key else None)
                or self._fallback_api_key
            )
            if not self.use_openai_whisper or not api_key:
                logger.warning("OpenAI API key not available. Cannot use Vision API.")
                return ""

            logger.info(f"STEP 2: Analyzing {len(frame_paths)} frames with OpenAI Vision API")

            client = OpenAI(api_key=api_key)
            descriptions = []
            
            # Analyze each frame
            for i, frame_path in enumerate(frame_paths):
                try:
                    logger.info(f"  Analyzing frame {i+1}/{len(frame_paths)}...")
                    
                    # Read frame image and convert to base64
                    with open(frame_path, 'rb') as f:
                        image_data = base64.standard_b64encode(f.read()).decode('utf-8')
                    
                    # Send to Vision API
                    response = client.chat.completions.create(
                        model="gpt-4o",
                        max_tokens=500,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/png;base64,{image_data}",
                                        },
                                    },
                                    {
                                        "type": "text",
                                        "text": """Describe everything you see in this video frame in detail. Include:
- Main objects and their colors
- Text or signs visible
- People and their appearance
- Scene and background
- Important details that would help identify this content

Be specific and descriptive."""
                                    }
                                ],
                            }
                        ],
                    )
                    
                    # Extract description from response
                    description = response.choices[0].message.content if response.choices else ""
                    
                    if description:
                        descriptions.append(f"[FRAME {i+1}]\n{description}")
                        logger.info(f"  ✓ Frame {i+1}: Analyzed successfully ({len(description)} characters)")
                    else:
                        logger.warning(f"  ✗ Frame {i+1}: No description returned")
                        
                except Exception as e:
                    logger.warning(f"  ✗ Frame {i+1}: Failed to analyze - {str(e)}")
                    continue
            
            # Combine all descriptions
            combined_description = "\n\n".join(descriptions)
            logger.info(f"STEP 2 COMPLETE: Generated {len(descriptions)}/{len(frame_paths)} frame descriptions ({len(combined_description)} characters)")
            
            return combined_description
            
        except ImportError:
            logger.error("openai library not installed or not available")
            return ""
        except Exception as e:
            logger.error(f"Error analyzing frames with Vision API: {str(e)}")
            return ""

    async def _extract_visual_content_fallback(self, frame_paths: list, video_metadata: Dict[str, Any]) -> str:
        """
        STEP 3 (Fallback): If Vision API unavailable, try OCR or generate metadata description.
        
        Args:
            frame_paths: List of paths to frame images
            video_metadata: Metadata from video extraction
            
        Returns:
            Description based on OCR or metadata
        """
        logger.info("STEP 3: Using fallback method (Vision API unavailable)")
        
        # Try OCR first
        try:
            import pytesseract
            from PIL import Image
            
            logger.info("  Attempting OCR (Optical Character Recognition)...")
            ocr_texts = []
            
            for i, frame_path in enumerate(frame_paths):
                try:
                    image = Image.open(frame_path)
                    text = pytesseract.image_to_string(image)
                    if text.strip():
                        ocr_texts.append(f"[FRAME {i+1}]\n{text}")
                        logger.info(f"  ✓ Frame {i+1}: OCR found {len(text)} characters")
                except Exception as e:
                    logger.error(f"  ✗ Frame {i+1}: OCR failed - {str(e)}")
            
            if ocr_texts:
                combined_ocr = "\n\n".join(ocr_texts)
                logger.info(f"STEP 3 COMPLETE: OCR extraction successful ({len(combined_ocr)} characters)")
                return combined_ocr
                
        except ImportError:
            logger.error("pytesseract not installed or tesseract not available")
        except Exception as e:
            logger.error(f"OCR extraction failed: {str(e)}")
        
        # Fall back to metadata description
        logger.info("  OCR failed, generating metadata description...")
        
        try:
            description_parts = []
            description_parts.append("[VIDEO CONTENT - VISUAL ANALYSIS FALLBACK]")
            description_parts.append("=" * 60)
            description_parts.append("")
            description_parts.append("This video contains visual content. Since visual analysis is unavailable,")
            description_parts.append("here are the video specifications:")
            description_parts.append("")
            
            if video_metadata:
                if 'duration_seconds' in video_metadata:
                    duration = video_metadata['duration_seconds']
                    minutes = int(duration // 60)
                    seconds = int(duration % 60)
                    description_parts.append(f"Duration: {minutes}m {seconds}s")
                
                if 'resolution' in video_metadata:
                    description_parts.append(f"Resolution: {video_metadata['resolution']}")
                
                if 'frame_rate' in video_metadata:
                    description_parts.append(f"Frame Rate: {video_metadata['frame_rate']} fps")
                
                if 'total_frames' in video_metadata:
                    description_parts.append(f"Total Frames: {video_metadata['total_frames']}")
            
            description_parts.append("")
            description_parts.append("The video contains visual elements that may include:")
            description_parts.append("- Objects and products")
            description_parts.append("- People and scenes")
            description_parts.append("- Text or documents")
            description_parts.append("- Various other visual content")
            description_parts.append("")
            description_parts.append("For better searchability, consider adding descriptive tags when uploading.")
            
            fallback_text = "\n".join(description_parts)
            logger.info(f"STEP 3 COMPLETE: Generated metadata description ({len(fallback_text)} characters)")
            return fallback_text
            
        except Exception as e:
            logger.error(f"Fallback description generation failed: {str(e)}")
            return ""

    async def process_file(self, file_path: str, tenant_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """
        Main async entry point for video file extraction.
        Handles both local files and URLs.

        Args:
            file_path: Local path to the video file or URL.
            **kwargs: Extraction parameters

        Returns:
            Dict containing:
                - text: Transcribed text content from video audio
                - metadata: Video file stats and transcription metadata
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        logger.info(f"Processing video file: {file_path}")

        temp_file_path = None
        temp_audio_path = None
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

            # Get video format
            video_format = self._get_video_format(file_to_process)
            
            # Verify it's a supported video format
            if f".{video_format}" not in self.supported_formats:
                return {
                    "error": f"Unsupported video format: {video_format}. Supported: {', '.join(self.supported_formats)}",
                    "status": 400,
                    "text": "",
                    "metadata": None
                }

            # Extract video metadata
            video_metadata = await self._extract_video_metadata(file_to_process)

            # Extract audio from video (with compression enabled to reduce file size)
            temp_audio_path = await self._extract_audio_from_video(file_to_process, compress=True)

            # Transcribe audio (only if audio stream exists)
            if temp_audio_path:
                if self.use_openai_whisper:
                    try:
                        transcribed_text = await self._transcribe_with_openai(temp_audio_path, tenant_id=tenant_id)
                    except Exception as e:
                        logger.warning(f"OpenAI transcription failed: {str(e)}. Falling back to local Whisper.")
                        if self.whisper_model:
                            transcribed_text = await self._transcribe_with_local_whisper(temp_audio_path)
                        else:
                            raise Exception("Both OpenAI and local Whisper transcription failed.")
                else:
                    transcribed_text = await self._transcribe_with_local_whisper(temp_audio_path)
            else:
                logger.info("No audio stream found. Skipping audio transcription.")
                transcribed_text = ""

            # STEP 4: Extract visual content from video (ALWAYS extract frames)
            visual_text = ""
            extraction_methods = []
            frame_paths = []
            
            # Track which extraction methods were used
            if transcribed_text:
                extraction_methods.append('audio_transcription')
            
            # ALWAYS extract visual content from frames (whether or not audio exists)
            logger.info("STEP 4: Extracting visual content from video...")
            
            # Step 1: Extract frames
            frame_paths = await self._extract_frames_from_video(file_to_process, num_frames=5)
            
            if frame_paths:
                # Step 2: Try Vision API first
                visual_text = await self._analyze_frames_with_vision(frame_paths, tenant_id=tenant_id)
                
                if visual_text:
                    extraction_methods.append('vision_api')
                    logger.info(f"✓ Vision API analysis successful")
                else:
                    # Step 3: Fallback if Vision API failed
                    visual_text = await self._extract_visual_content_fallback(frame_paths, video_metadata)
                    if visual_text:
                        extraction_methods.append('ocr_or_metadata')
                        logger.info(f"✓ Fallback extraction successful")
            else:
                logger.warning("Could not extract frames from video")
            
            # Combine audio and visual content
            final_text = transcribed_text
            if visual_text:
                if final_text:
                    final_text += "\n\n[VISUAL CONTENT FROM VIDEO]\n" + visual_text
                else:
                    final_text = visual_text

            # Print the extracted text for verification before embedding
            logger.info("\n" + "="*70)
            logger.info("🎬 VIDEO CONTENT TO BE EMBEDDED")
            logger.info("="*70)
            logger.info(f"Source: {file_path}")
            logger.info(f"Format: {video_format}")
            logger.info(f"Extraction Methods: {', '.join(extraction_methods)}")
            logger.info("-"*70)
            if transcribed_text:
                logger.info("📝 TRANSCRIBED TEXT FROM VIDEO AUDIO:")
                logger.info("-"*70)
                logger.info(transcribed_text)
                logger.info("-"*70)
            if visual_text:
                logger.info("🖼️  VISUAL CONTENT:")
                logger.info("-"*70)
                logger.info(visual_text)
                logger.info("-"*70)
            logger.info(f"Total characters: {len(final_text)}")
            logger.info("="*70 + "\n")

            # Build metadata
            metadata = {
                'source': file_path,
                'file_format': video_format,
                'transcribed_text_length': len(transcribed_text),
                'visual_text_length': len(visual_text),
                'total_text_length': len(final_text),
                'extraction_methods': extraction_methods,
                'video_metadata': video_metadata,
                'transcription_method': 'openai_whisper' if self.use_openai_whisper else 'local_whisper',
                'transcription_timestamp': datetime.now(timezone.utc).isoformat()
            }

            return {
                "text": final_text,
                "metadata": metadata,
                "status": 200
            }
        
        finally:
            # Clean up frame files
            try:
                for frame_path in frame_paths:
                    if os.path.exists(frame_path):
                        os.unlink(frame_path)
            except Exception as e:
                logger.error(f"Failed to clean up frame files: {str(e)}")
            
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary video file: {temp_file_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary video file {temp_file_path}: {str(e)}")

    async def extract(self, file_path: str, original_source: str = None, **kwargs) -> Dict[str, Any]:
        """
        Wrapper for process_file for consistency with other extractors.
        
        Args:
            file_path: Path to video file
            original_source: Original source URL (if downloaded from URL)
            **kwargs: Additional extraction parameters
            
        Returns:
            Dictionary with extraction results
        """
        return await self.process_file(file_path, **kwargs)
