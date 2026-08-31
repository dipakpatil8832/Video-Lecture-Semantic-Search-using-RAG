import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# Base Directories
BASE_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BASE_DIR / "Videos"
AUDIOS_DIR = BASE_DIR / "audios"
DATA_DIR = BASE_DIR / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Ensure essential directories exist
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
AUDIOS_DIR.mkdir(parents=True, exist_ok=True)
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Transcription Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
# Groq model for audio transcription
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"

# Embedding & Vector Database Configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
CHROMA_COLLECTION_NAME = "python_lecture_chunks"

# Chunking Configuration
# Window size in seconds for grouping speech segments
CHUNK_WINDOW_SECONDS = 35.0
CHUNK_OVERLAP_SECONDS = 10.0
MIN_CHUNK_CHAR_LEN = 40

# Supported Video & Audio Extensions
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"}
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}

def format_timestamp(seconds: float) -> str:
    """Converts a float number of seconds into MM:SS or HH:MM:SS format."""
    total_seconds = int(round(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"

def clean_video_title(filename: str) -> str:
    """Cleans raw lecture video filename into a clean, human-readable title."""
    name = Path(filename).stem
    # Remove resolution tags like (360P), (720P), etc.
    import re
    name = re.sub(r"\(\d+P\)", "", name, flags=re.IGNORECASE)
    # Remove trailing numbering like _1, _2
    name = re.sub(r"_\d+$", "", name)
    # Replace multiple underscores or dashes with spaces
    name = name.replace("_", " ").strip()
    return name
