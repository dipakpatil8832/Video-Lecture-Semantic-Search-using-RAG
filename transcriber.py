import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import config

_LOCAL_WHISPER_MODEL = None

def get_local_whisper_model(model_size: str = None):
    """Loads and caches local Whisper model in memory."""
    global _LOCAL_WHISPER_MODEL
    import whisper
    import torch

    if model_size is None:
        model_size = config.WHISPER_MODEL_SIZE
        
    if _LOCAL_WHISPER_MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading local Whisper model '{model_size}' on {device}...")
        _LOCAL_WHISPER_MODEL = whisper.load_model(model_size, device=device)
    return _LOCAL_WHISPER_MODEL

def get_transcript_cache_path(video_stem: str) -> Path:
    """Returns the JSON cache path for a transcript."""
    safe_stem = "".join(c if c.isalnum() or c in " ._-" else "_" for c in video_stem)
    return config.TRANSCRIPTS_DIR / f"{safe_stem}.json"

def transcribe_audio_groq(audio_path: Path, api_key: str, model: str = config.GROQ_WHISPER_MODEL) -> Dict[str, Any]:
    """Transcribes audio using Groq Cloud's ultra-fast Whisper API."""
    from groq import Groq
    
    client = Groq(api_key=api_key)
    audio_path = Path(audio_path)
    
    # Check file size (Groq max audio file size is 25MB)
    if audio_path.stat().st_size > 24 * 1024 * 1024:
        raise ValueError(f"Audio file {audio_path.name} exceeds Groq 25MB limit. Use local Whisper for very large files.")

    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            file=(audio_path.name, f.read()),
            model=model,
            response_format="verbose_json",
            timestamp_granularities=["segment"]
        )
    
    # Parse segments from response
    segments = []
    # Groq response can be dict or object
    raw_segments = getattr(response, "segments", None) or response.get("segments", [])
    for idx, seg in enumerate(raw_segments):
        if isinstance(seg, dict):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            text = seg.get("text", "").strip()
        else:
            start = float(getattr(seg, "start", 0.0))
            end = float(getattr(seg, "end", 0.0))
            text = getattr(seg, "text", "").strip()
        
        if text:
            segments.append({
                "id": idx,
                "start": round(start, 2),
                "end": round(end, 2),
                "text": text
            })
            
    language = getattr(response, "language", "") or (response.get("language", "") if isinstance(response, dict) else "")
    duration = getattr(response, "duration", 0.0) or (response.get("duration", 0.0) if isinstance(response, dict) else 0.0)
    
    return {
        "engine": "groq",
        "model": model,
        "language": language,
        "duration": duration,
        "segments": segments
    }

def transcribe_audio_local(audio_path: Path, model_size: str = None, task: str = "transcribe", language: Optional[str] = None) -> Dict[str, Any]:
    """Transcribes audio using local OpenAI Whisper."""
    model = get_local_whisper_model(model_size)
    audio_path = Path(audio_path)
    
    kwargs = {"task": task, "verbose": False}
    if language:
        kwargs["language"] = language
        
    result = model.transcribe(str(audio_path), **kwargs)
    
    segments = []
    for idx, seg in enumerate(result.get("segments", [])):
        text = seg.get("text", "").strip()
        if text:
            segments.append({
                "id": idx,
                "start": round(float(seg.get("start", 0.0)), 2),
                "end": round(float(seg.get("end", 0.0)), 2),
                "text": text
            })
            
    return {
        "engine": "local_whisper",
        "model": model_size or config.WHISPER_MODEL_SIZE,
        "language": result.get("language", ""),
        "duration": segments[-1]["end"] if segments else 0.0,
        "segments": segments
    }

def transcribe_video_audio(
    video_stem: str,
    audio_path: Path,
    video_title: str = "",
    use_groq: bool = False,
    groq_api_key: Optional[str] = None,
    force: bool = False
) -> Dict[str, Any]:
    """
    Transcribes audio for a video and caches the timestamped transcript JSON.
    Auto-detects whether to use Groq API or Local Whisper.
    """
    cache_path = get_transcript_cache_path(video_stem)
    
    if cache_path.exists() and not force:
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data.get("segments"):
                    return data
        except Exception:
            pass  # Re-transcribe if cache file is corrupted

    api_key = groq_api_key or config.GROQ_API_KEY
    if use_groq and api_key:
        print(f"Transcribing '{video_stem}' via Groq Whisper API...")
        try:
            raw_result = transcribe_audio_groq(audio_path, api_key)
        except Exception as e:
            print(f"Groq transcription failed ({e}). Falling back to local Whisper...")
            raw_result = transcribe_audio_local(audio_path)
    else:
        print(f"Transcribing '{video_stem}' via Local Whisper...")
        raw_result = transcribe_audio_local(audio_path)

    transcript_record = {
        "video_stem": video_stem,
        "video_title": video_title or config.clean_video_title(video_stem),
        "audio_path": str(audio_path),
        "engine": raw_result.get("engine", "local_whisper"),
        "model": raw_result.get("model", ""),
        "language": raw_result.get("language", ""),
        "duration": raw_result.get("duration", 0.0),
        "total_segments": len(raw_result.get("segments", [])),
        "segments": raw_result.get("segments", [])
    }
    
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(transcript_record, f, indent=2, ensure_ascii=False)
        
    return transcript_record
