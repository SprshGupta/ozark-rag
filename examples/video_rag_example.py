"""
Example: Video RAG Implementation Test
======================================

This script demonstrates how to use the Video RAG system in IntelliRAG.
Run this to test video transcription and ingestion.
"""

import asyncio
import os
import sys
from pathlib import Path

# Add parent directory to path so we can import app module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../app')))

# Example 1: Direct Video Transcription
# ======================================

async def example_direct_transcription():
    """Extract text directly from a video file"""
    try:
        from app.services.ingestion.data_extraction.video_extract import VideoExtractor
    except ImportError as e:
        print(f"\n⚠️  Cannot import VideoExtractor: {e}")
        print("    Make sure dependencies are installed: pip install openai-whisper opencv-python")
        return None
    
    print("\n" + "="*60)
    print("EXAMPLE 1: Direct Video Transcription")
    print("="*60)
    
    # Initialize with local Whisper model (or use VideoExtractor(use_openai_whisper=True) for API)
    extractor = VideoExtractor(use_openai_whisper=False)
    
    # Transcribe local video file
    # Use cross-platform path - adjust this to your actual video file location
    video_file = os.path.expanduser("~/Downloads/What is Retrieval-Augmented Generation (RAG)_.mp4")
    
    if os.path.exists(video_file):
        print(f"\n🎬 Processing: {video_file}")
        result = await extractor.extract(file_path=video_file)
        
        print(f"\n✅ Status: {result['status']}")
        
        if result['status'] == 200:
            print(f"\n📝 Full Transcribed Text:")
            print(f"━" * 60)
            print(result['text'])
            print(f"━" * 60)
            
            print(f"\n📊 Metadata:")
            if result.get('metadata'):
                for key, value in result['metadata'].items():
                    if key != 'video_metadata':
                        print(f"  - {key}: {value}")
                    else:
                        print(f"  - video_metadata:")
                        if isinstance(value, dict):
                            for sub_key, sub_value in value.items():
                                print(f"      • {sub_key}: {sub_value}")
        else:
            print(f"\n⚠️  Extraction error: {result.get('error', 'Unknown error')}")
        
        return result
    else:
        print(f"\n⚠️  Video file not found: {video_file}")
        print("    Please provide a valid video file path")
        return None


# Example 2: Full Video Ingestion Pipeline
# ==========================================

async def example_full_ingestion():
    """Process video through the full ingestion pipeline"""
    try:
        from app.routers.ingest import trigger_ingestion
        from app.schemas.ingest import IngestRequest, DataSource, SourceType, DocumentType
    except (ImportError, TypeError, Exception) as e:
        print(f"\n⚠️  Cannot import FastAPI modules: {e}")
        print("    This example requires running within the FastAPI application context")
        print("    showing expected request/response structure instead...")
    
    print("\n" + "="*60)
    print("EXAMPLE 2: Full Video Ingestion Pipeline")
    print("="*60)
    
    # Option A: Upload from URL
    try:
        from app.schemas.ingest import IngestRequest, DataSource, SourceType, DocumentType
        
        ingest_request = IngestRequest(
            source=DataSource(
                source_url="https://example.com/tutorial-video.mp4",
                source_type=SourceType.document,
                document_type=DocumentType.mp4,
                agent_id="your-agent-id"
            ),
            tenant_id="your-tenant-id"
        )
        
        print("\n📋 Ingestion Request:")
        print(f"  - Source URL: {ingest_request.source.source_url}")
        print(f"  - Document Type: {ingest_request.source.document_type}")
        print(f"  - Agent ID: {ingest_request.source.agent_id}")
    except ImportError:
        print("\n📋 Expected Ingestion Request (schemas not available):")
        print("  - Source URL: https://example.com/tutorial-video.mp4")
        print("  - Document Type: mp4")
        print("  - Agent ID: your-agent-id")
    
    # Note: Actual API call would require FastAPI context and authentication
    print("\n💡 In production, this would:")
    print("  1. Download video from URL")
    print("  2. Extract audio from video")
    print("  3. Transcribe audio to text")
    print("  4. Split into chunks")
    print("  5. Generate embeddings")
    print("  6. Index in vector store")
    print("  7. Enable semantic search across video content")


# Example 3: Comparison of Transcription Methods
# ================================================

async def example_transcription_comparison():
    """Compare OpenAI Whisper API vs Local Whisper model"""
    from app.services.ingestion.data_extraction.video_extract import VideoExtractor
    import time
    
    print("\n" + "="*60)
    print("EXAMPLE 3: Video Transcription Methods Comparison")
    print("="*60)
    
    video_file = os.path.expanduser("~/Downloads/What is Retrieval-Augmented Generation (RAG)_.mp4")

    
    if not os.path.exists(video_file):
        print(f"\n⚠️  Video file not found: {video_file}")
        print("    Showing comparison methodology only")
        print("\nComparison:")
        print("\n  OpenAI Whisper API:")
        print("    ✅ Pros:  Fast, accurate, cloud-based")
        print("    ❌ Cons:  Costs money, requires internet, 25MB limit")
        print("    📊 Time: 10-30 seconds for 5min video")
        print("    💰 Cost: $0.02 per minute (~$1 for 1 hour)")
        
        print("\n  Local Whisper Model:")
        print("    ✅ Pros:  Free, offline, no limits")
        print("    ❌ Cons:  Slower, resource-intensive")
        print("    📊 Time: 30-120 seconds for 5min video")
        print("    💰 Cost: Free (after initial setup)")
        return None
    
    # Test both methods
    print(f"\n🎬 Testing with: {video_file}\n")
    
    result_openai = None
    result_local = None
    
    # Method 1: OpenAI Whisper API
    if True:  # Set to True if OPENAI_API_KEY is configured
        print("🔄 Method 1: OpenAI Whisper API")
        extractor_openai = VideoExtractor(use_openai_whisper=True)
        start = time.time()
        result_openai = await extractor_openai.extract(file_path=video_file)
        duration_openai = time.time() - start
        
        print(f"   ✅ Status: {result_openai['status']}")
        print(f"   ⏱️  Duration: {duration_openai:.2f}s")
        print(f"   📝 Text length: {len(result_openai.get('text', ''))} chars")
        if result_openai['status'] == 200 and result_openai.get('text'):
            print(f"   📄 Transcribed Text:")
            print(f"   " + "─" * 56)
            for line in result_openai['text'].split('\n'):
                print(f"   {line}")
            print(f"   " + "─" * 56)
    
    # Method 2: Local Whisper Model
    print("\n🔄 Method 2: Local Whisper Model")
    extractor_local = VideoExtractor(use_openai_whisper=False)
    start = time.time()
    result_local = await extractor_local.extract(file_path=video_file)
    duration_local = time.time() - start
    
    print(f"   ✅ Status: {result_local['status']}")
    print(f"   ⏱️  Duration: {duration_local:.2f}s")
    print(f"   📝 Text length: {len(result_local.get('text', ''))} chars")
    if result_local['status'] == 200 and result_local.get('text'):
        print(f"   📄 Transcribed Text:")
        print(f"   " + "─" * 56)
        for line in result_local['text'].split('\n'):
            print(f"   {line}")
        print(f"   " + "─" * 56)
    
    # Summary
    print("\n📊 Summary:")
    if duration_openai > 0:
        print(f"   Local model was {duration_local/duration_openai:.1f}x slower than API")
    else:
        print("   (Results may not be comparable due to API errors)")
    
    return {
        "method1": result_openai,
        "method2": result_local
    }


# Example 4: Using Video in RAG Queries
# =======================================

async def example_rag_search():
    """Show how to search across video and other documents"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Unified RAG Search (Video + Documents)")
    print("="*60)
    
    print("\n📚 Indexed Content:")
    print("  • PDF: Tutorial_Guide.pdf")
    print("  • Video: Setup_Tutorial.mp4")
    print("  • Audio: Podcast_Episode.mp3")
    
    print("\n🔍 User Query:")
    print("  'How do I set up the system?'")
    
    print("\n✨ System finds relevant chunks:")
    print("  1. [PDF] Tutorial_Guide.pdf (Page 5) - 0.96 similarity")
    print("  2. [Video] Setup_Tutorial.mp4 (0:45-1:30) - 0.94 similarity")
    print("  3. [Audio] Podcast_Episode.mp3 (timestamp: 12:15) - 0.89 similarity")
    
    print("\n🤖 LLM generates answer from all sources:")
    print('  "Based on the documentation, video tutorial, and podcast,')
    print('  here are the complete setup steps..."')
    
    print("\n💡 Video content is fully integrated with text and audio search!")


# Example 5: Production Setup Checklist
# ======================================

def example_production_setup():
    """Show production setup checklist"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Production Setup Checklist")
    print("="*60)
    
    checklist = [
        ("Install dependencies", "pip install openai-whisper opencv-python"),
        ("Configure OpenAI key", "Set OPENAI_API_KEY in config"),
        ("Test with sample video", "Run example_direct_transcription()"),
        ("Monitor costs", "Track Whisper API usage"),
        ("Set up monitoring", "Log video transcription metrics"),
        ("Configure storage", "Ensure S3/storage is ready"),
        ("Test full pipeline", "Upload video → Search results"),
        ("Train team", "Document video RAG features"),
    ]
    
    print("\n✅ Production Setup Steps:\n")
    for i, (step, action) in enumerate(checklist, 1):
        print(f"  {i}. {step}")
        print(f"     → {action}")
        print()


# Example 6: Supported Video Formats
# ===================================

def example_supported_formats():
    """Show all supported video formats"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Supported Video Formats")
    print("="*60)
    
    formats = {
        "MP4": {"extension": ".mp4", "use_case": "Most common, streaming"},
        "AVI": {"extension": ".avi", "use_case": "Windows media, archives"},
        "MOV": {"extension": ".mov", "use_case": "Apple/QuickTime format"},
        "MKV": {"extension": ".mkv", "use_case": "High quality, multiple streams"},
        "FLV": {"extension": ".flv", "use_case": "Flash video, streaming"},
        "WMV": {"extension": ".wmv", "use_case": "Windows media"},
        "WEBM": {"extension": ".webm", "use_case": "Web video, open source"},
        "3GP": {"extension": ".3gp", "use_case": "Mobile phones"},
    }
    
    print("\n📊 Supported Formats:\n")
    for name, info in formats.items():
        print(f"  {name:10} {info['extension']:10} - {info['use_case']}")


# Main execution
# ==============

def print_transcription_summary(results):
    """Print a comprehensive summary of all transcriptions"""
    print("\n" + "#"*60)
    print("# TRANSCRIPTION SUMMARY - ALL EXAMPLES")
    print("#"*60)
    
    # Example 1
    if results.get("example1") and results["example1"].get('status') == 200:
        print("\n📌 EXAMPLE 1: Direct Video Transcription")
        print("─" * 60)
        print(results["example1"]['text'])
        print("─" * 60)
    
    # Example 3 - Method 1
    if results.get("example3_method1") and results["example3_method1"].get('status') == 200:
        print("\n📌 EXAMPLE 3 - Method 1: OpenAI Whisper API")
        print("─" * 60)
        print(results["example3_method1"]['text'])
        print("─" * 60)
    
    # Example 3 - Method 2
    if results.get("example3_method2") and results["example3_method2"].get('status') == 200:
        print("\n📌 EXAMPLE 3 - Method 2: Local Whisper Model")
        print("─" * 60)
        print(results["example3_method2"]['text'])
        print("─" * 60)
    
    if not any(results.values()):
        print("\n⚠️  No successful transcriptions to display")


async def main():
    """Run all examples"""
    print("\n" + "#"*60)
    print("# VIDEO RAG - IMPLEMENTATION EXAMPLES")
    print("#"*60)
    
    # Store results for summary
    results = {
        "example1": None,
        "example3_method1": None,
        "example3_method2": None,
    }
    
    # Run examples
    try:
        result = await example_direct_transcription()
        results["example1"] = result
    except Exception as e:
        print(f"\n⚠️  Example 1 error: {e}")
    
    await example_full_ingestion()
    
    try:
        result = await example_transcription_comparison()
        if result:
            results["example3_method1"] = result.get("method1")
            results["example3_method2"] = result.get("method2")
    except Exception as e:
        print(f"\n⚠️  Example 3 error: {e}")
    
    await example_rag_search()
    
    example_production_setup()
    
    example_supported_formats()
    
    # Print summary of all transcriptions
    print_transcription_summary(results)
    
    print("\n" + "#"*60)
    print("# END OF EXAMPLES")
    print("#"*60)
    print("\n📖 For more details, see: VIDEO_RAG_GUIDE.md")
    print("📋 Quick reference: VIDEO_RAG_QUICK_REFERENCE.md")
    print()


if __name__ == "__main__":
    asyncio.run(main())
