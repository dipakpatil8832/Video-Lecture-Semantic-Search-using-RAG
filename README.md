# 🎬 Automated RAG-Based Python Video Recommendation System

An end-to-end automated video recommendation and timestamp pinpointing system built for lecture video libraries. Given any topic query (e.g. `"python list"` or `"string slicing"`), the system searches the vectorized speech transcripts, identifies the single best lecture video explaining that topic, and returns the exact start timestamp (`MM:SS`) to jump straight to the relevant explanation.

---

![RAG Video Recommendation System](assets/rag-video-recommender.png)

---
## 🌟 Key Features

- **100% Automated Pipeline**: Zero manual transcription, tagging, or annotation.
- **Flexible Speech Transcription**:
  - **Local Whisper** (`base`, `small`, `medium`): 100% offline and free with no API keys required.
  - **Groq Cloud Whisper API** (`whisper-large-v3-turbo`): Optional free-tier cloud transcription for ultra-fast processing.
- **Timestamp-Aware Semantic Chunking**: Keeps continuous speech aligned with precise `start_time` and `end_time` markers.
- **Local Embedding Vector Store**: Powered by `sentence-transformers` (`all-MiniLM-L6-v2`) and local `ChromaDB`.
- **Intelligent Video & Timestamp Ranking**: Aggregates multi-chunk relevance scores per lecture to find the peak timestamp and overall topical match.
- **Dual Interface**:
  - **Modern Streamlit Web App**: Interactive search, embedded video player with timestamp jumping, confidence metrics, transcript viewer, and one-click indexing dashboard.
  - **Terminal CLI**: Headless indexing, query search, and statistics.

---

## 📁 System Architecture

```
d:/RAG Base Ai/
├── Videos/                 # Your raw Python lecture video files (.mp4, .mkv, etc.)
├── audios/                 # Automatically extracted 16kHz mono audio (.mp3)
├── data/
│   ├── transcripts/        # Timestamped JSON transcript cache
│   └── chroma_db/          # Persistent ChromaDB vector database
├── config.py               # Global settings, model names & paths
├── audio_extractor.py      # Automated FFmpeg audio extraction
├── transcriber.py          # Local Whisper / Groq Whisper transcriber
├── chunker.py              # Timestamp-preserving sliding window chunker
├── vector_store.py         # ChromaDB + SentenceTransformers integration
├── recommender.py          # Topic search & video timestamp ranking
├── pipeline.py             # Full end-to-end ingestion coordinator
├── cli.py                  # Command-line interface
├── app.py                  # Streamlit Web Dashboard & Video Player
├── requirements.txt        # Python package dependencies
└── .env.example            # Environment variables template
```

---

## 🚀 Quick Start

### 1. Place Videos
Place your video files (`.mp4`, `.mkv`, etc.) into the `Videos/` directory.

### 2. Run Ingestion / Indexing
Index your videos locally using the CLI:
```bash
python cli.py index
```
*(Optional)* If you have a free Groq API key:
```bash
python cli.py index --use-groq --groq-key "YOUR_GROQ_KEY"
```

### 3. Query via CLI
Ask for any topic directly from your terminal:
```bash
python cli.py query "python list"
python cli.py query "how to slice strings"
python cli.py query "for loops in python"
```

### 4. Launch Interactive Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` to search topics, view match confidence, read transcript snippets, and play the lecture video starting at the exact timestamp!
