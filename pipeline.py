import os
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable
import config
from audio_extractor import extract_audio_from_video
from transcriber import transcribe_video_audio, get_transcript_cache_path
from chunker import create_timestamped_chunks
from vector_store import VideoVectorStore

def run_indexing_pipeline(
    videos_dir: Path = config.VIDEOS_DIR,
    use_groq: bool = False,
    groq_api_key: Optional[str] = None,
    force: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> Dict[str, Any]:
    """
    Automated end-to-end ingestion and indexing pipeline:
    1. Scan video files (.mp4, .mkv, etc.)
    2. Extract audio (FFmpeg, 16kHz mono MP3)
    3. Transcribe speech with timestamps (Local Whisper or Groq API)
    4. Chunk transcripts preserving timestamps
    5. Vectorize & Index chunks in local ChromaDB with sentence-transformers
    """
    videos_dir = Path(videos_dir)
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory does not exist: {videos_dir}")

    video_files = [
        f for f in videos_dir.iterdir()
        if f.is_file() and f.suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS
    ]

    total_videos = len(video_files)
    if total_videos == 0:
        return {"status": "empty", "message": f"No video files found in {videos_dir}", "processed": 0}

    print(f"\n=======================================================")
    print(f"  Starting Automated Video RAG Ingestion Pipeline")
    print(f"  Total Videos Found: {total_videos}")
    print(f"  Transcription Mode: {'Groq Cloud Whisper' if (use_groq and (groq_api_key or config.GROQ_API_KEY)) else 'Local Whisper'}")
    print(f"=======================================================\n")

    vector_store = VideoVectorStore()
    indexed_stems = vector_store.get_indexed_video_stems()

    processed_count = 0
    skipped_count = 0
    total_chunks_added = 0
    details = []

    for idx, video_file in enumerate(video_files):
        video_stem = video_file.stem
        video_title = config.clean_video_title(video_file.name)
        pct = round((idx / total_videos) * 100, 1)

        msg = f"[{idx+1}/{total_videos}] Processing: '{video_title}'"
        print(f"\n{msg}")
        if progress_callback:
            progress_callback(msg, pct)

        # Check if already indexed and not force
        if video_stem in indexed_stems and not force and get_transcript_cache_path(video_stem).exists():
            print(f"   -> Already indexed in ChromaDB. Skipping.")
            skipped_count += 1
            details.append({"video": video_stem, "status": "skipped", "reason": "already indexed"})
            continue

        start_t = time.time()

        # Step 1: Extract Audio
        print("   1. Extracting audio with FFmpeg...")
        audio_path = extract_audio_from_video(video_file, force=force)

        # Step 2: Transcribe with Timestamps
        print("   2. Transcribing audio to timestamped segments...")
        transcript_data = transcribe_video_audio(
            video_stem=video_stem,
            audio_path=audio_path,
            video_title=video_title,
            use_groq=use_groq,
            groq_api_key=groq_api_key,
            force=force
        )

        # Step 3: Chunk Transcripts with Timestamps
        print("   3. Generating timestamp-aligned semantic chunks...")
        chunks = create_timestamped_chunks(transcript_data)
        print(f"      -> Created {len(chunks)} chunks.")

        # Step 4: Index into ChromaDB
        print("   4. Vectorizing and upserting into ChromaDB...")
        if video_stem in indexed_stems:
            vector_store.delete_video(video_stem)
            
        added = vector_store.add_chunks(chunks)
        total_chunks_added += added
        processed_count += 1
        elapsed = round(time.time() - start_t, 2)

        print(f"   [OK] Completed in {elapsed}s. Chunks stored: {added}")
        details.append({
            "video": video_stem,
            "title": video_title,
            "status": "indexed",
            "chunks": added,
            "duration": transcript_data.get("duration", 0),
            "elapsed_seconds": elapsed
        })

    if progress_callback:
        progress_callback("All videos indexed successfully!", 100.0)

    summary = {
        "status": "success",
        "total_videos": total_videos,
        "processed": processed_count,
        "skipped": skipped_count,
        "total_chunks_added": total_chunks_added,
        "db_stats": vector_store.get_stats(),
        "details": details
    }
    return summary
