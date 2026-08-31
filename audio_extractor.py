import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
import config

def get_audio_path_for_video(video_path: Path) -> Path:
    """Generates a deterministic destination audio path for a given video."""
    video_stem = video_path.stem
    # Safe filename without strange special characters
    safe_name = "".join(c if c.isalnum() or c in " ._-" else "_" for c in video_stem)
    return config.AUDIOS_DIR / f"{safe_name}.mp3"

def extract_audio_from_video(video_path: Path, output_audio_path: Optional[Path] = None, force: bool = False) -> Path:
    """
    Extracts audio from a video file using FFmpeg, converting to 16kHz mono MP3
    which is optimized for Whisper speech-to-text.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    if output_audio_path is None:
        output_audio_path = get_audio_path_for_video(video_path)
    else:
        output_audio_path = Path(output_audio_path)
        
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Skip if audio already exists and is non-empty unless force is True
    if output_audio_path.exists() and output_audio_path.stat().st_size > 1000 and not force:
        return output_audio_path

    # FFmpeg command: extract audio, 16kHz sample rate, 1 audio channel (mono)
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-q:a", "2",
        str(output_audio_path)
    ]
    
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed for {video_path}:\n{result.stderr}")
        
    return output_audio_path

def extract_all_videos_in_dir(videos_dir: Path = config.VIDEOS_DIR, force: bool = False) -> Dict[str, Dict[str, Path]]:
    """
    Scans videos directory and extracts audio for all supported video formats.
    Returns dictionary mapping video id/stem to paths: {'video_path': Path, 'audio_path': Path}
    """
    videos_dir = Path(videos_dir)
    if not videos_dir.exists():
        return {}
        
    video_files = [
        f for f in videos_dir.iterdir()
        if f.is_file() and f.suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS
    ]
    
    extracted_map = {}
    for video_file in video_files:
        audio_path = extract_audio_from_video(video_file, force=force)
        extracted_map[video_file.stem] = {
            "video_path": video_file,
            "audio_path": audio_path,
            "title": config.clean_video_title(video_file.name)
        }
        
    return extracted_map

if __name__ == "__main__":
    print(f"Scanning '{config.VIDEOS_DIR}' for videos...")
    mapping = extract_all_videos_in_dir()
    print(f"Successfully processed {len(mapping)} videos.")
    for stem, paths in mapping.items():
        print(f" - [{stem}] -> Audio: {paths['audio_path'].name}")
