import os
import json
import base64
from pathlib import Path
import streamlit as st
import config
from vector_store import VideoVectorStore
from recommender import VideoRecommender
from pipeline import run_indexing_pipeline

# Configure Streamlit Page
st.set_page_config(
    page_title="RAG Python Video Lecture Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dark-mode aesthetic
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60A5FA 0%, #A78BFA 50%, #F472B6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    
    .recommendation-card {
        background: linear-gradient(145deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    }
    
    .video-badge {
        display: inline-block;
        background: #3B82F6;
        color: white;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 10px;
    }
    
    .timestamp-badge {
        display: inline-flex;
        align-items: center;
        background: #10B981;
        color: #064E3B;
        padding: 6px 14px;
        border-radius: 8px;
        font-size: 0.95rem;
        font-weight: 700;
        margin-right: 8px;
    }
    
    .confidence-badge {
        display: inline-block;
        background: #6366F1;
        color: white;
        padding: 6px 14px;
        border-radius: 8px;
        font-size: 0.95rem;
        font-weight: 700;
    }
    
    .snippet-box {
        background: #0F172A;
        border-left: 4px solid #60A5FA;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin-top: 14px;
        color: #CBD5E1;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    
    .alt-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .alt-card:hover {
        border-color: #60A5FA;
        transform: translateY(-2px);
    }
    
    .stat-box {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_vector_store():
    return VideoVectorStore()

@st.cache_resource
def get_recommender():
    return VideoRecommender(vector_store=get_vector_store())

# Initialize components
try:
    vector_store = get_vector_store()
    
    # Auto-bootstrap from committed transcripts if ChromaDB is fresh (e.g. Streamlit Cloud)
    if vector_store.collection.count() == 0 and config.TRANSCRIPTS_DIR.exists():
        transcript_files = list(config.TRANSCRIPTS_DIR.glob("*.json"))
        if transcript_files:
            from chunker import create_timestamped_chunks
            for tf in transcript_files:
                with open(tf, "r", encoding="utf-8") as f:
                    tdata = json.load(f)
                chunks = create_timestamped_chunks(tdata)
                vector_store.add_chunks(chunks)

    recommender = get_recommender()
    stats = vector_store.get_stats()
except Exception as e:
    st.error(f"Error initializing knowledge store: {e}")
    stats = {"total_videos": 0, "total_chunks": 0, "indexed_video_stems": []}

# Sidebar Navigation & Settings
with st.sidebar:
    st.image("https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/Python-Dark.svg", width=50)
    st.title("Settings & Index")
    
    st.markdown("### 📊 Index Statistics")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Videos", stats.get("total_videos", 0))
    with col2:
        st.metric("Chunks", stats.get("total_chunks", 0))
        
    st.markdown("---")
    st.markdown("### ⚙️ Ingestion Config")
    transcription_mode = st.radio(
        "Transcription Engine",
        options=["Local Whisper (100% Free & Offline)", "Groq Cloud Whisper (Ultra Fast)"],
        index=0
    )
    
    use_groq = "Groq" in transcription_mode
    groq_api_key = ""
    if use_groq:
        groq_api_key = st.text_input(
            "Groq API Key",
            value=config.GROQ_API_KEY,
            type="password",
            help="Free API key from console.groq.com"
        )
    
    force_reindex = st.checkbox("Force re-process all videos", value=False)
    
    if st.button("🚀 Run Auto-Indexing Pipeline", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(msg, pct):
            status_text.info(msg)
            progress_bar.progress(int(pct))

        try:
            with st.spinner("Processing video collection..."):
                res = run_indexing_pipeline(
                    use_groq=use_groq,
                    groq_api_key=groq_api_key,
                    force=force_reindex,
                    progress_callback=update_progress
                )
            st.success(f"Indexed {res.get('processed', 0)} videos ({res.get('total_chunks_added', 0)} chunks)!")
            st.cache_resource.clear()
            st.rerun()
        except Exception as err:
            st.error(f"Pipeline error: {err}")

    st.markdown("---")
    st.caption("End-to-End Automated RAG Video Recommender • Built with Whisper, ChromaDB & Sentence-Transformers")

# Main Content Tabs
tab_search, tab_library = st.tabs(["🔍 Search & Video Recommendation", "📂 Video Library & Transcripts"])

with tab_search:
    st.markdown('<div class="main-title">Python Video Topic Recommender</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Ask any Python topic and jump directly to the exact lecture video and timestamp.</div>', unsafe_allow_html=True)

    # Search Bar
    search_col, btn_col = st.columns([5, 1])
    with search_col:
        query_input = st.text_input(
            "Enter topic or question:",
            placeholder="e.g., python list, string slicing, dictionary methods, for loops, taking user input...",
            label_visibility="collapsed"
        )
    with btn_col:
        search_clicked = st.button("Search 🚀", use_container_width=True, type="primary")

    # Sample Quick Queries
    st.markdown("**Quick Topics:**")
    sample_cols = st.columns(6)
    sample_queries = [
        "python list",
        "list methods",
        "string slicing",
        "for loops",
        "dictionary methods",
        "taking user input"
    ]
    
    selected_sample = None
    for idx, sample in enumerate(sample_queries):
        with sample_cols[idx]:
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                selected_sample = sample

    active_query = selected_sample or (query_input.strip() if (search_clicked or query_input) else "")

    if active_query:
        with st.spinner(f"Finding best lecture video for '{active_query}'..."):
            rec_result = recommender.recommend(active_query)

        top_rec = rec_result.get("top_recommendation")
        if not top_rec:
            st.warning(f"No indexed videos found matching '{active_query}'. Make sure to index your video library from the sidebar.")
        else:
            # Top Recommendation Hero Section
            st.markdown("---")
            st.markdown("### 🏆 Top Recommended Video")

            col_player, col_info = st.columns([3, 2])

            with col_player:
                video_path_str = top_rec.get("video_path")
                start_seconds = int(top_rec.get("recommended_timestamp", 0))

                if video_path_str and Path(video_path_str).exists():
                    with open(video_path_str, "rb") as video_file:
                        video_bytes = video_file.read()
                    
                    st.video(video_bytes, start_time=start_seconds)
                    st.caption(f"▶ Currently cueing at **{top_rec['recommended_timestamp_str']}** ({start_seconds}s)")
                else:
                    st.info(f"Video file `{top_rec['video_filename']}` ready for playback.")

            with col_info:
                st.markdown(f'<span class="video-badge">Recommended Lecture</span>', unsafe_allow_html=True)
                st.markdown(f"### {top_rec['video_title']}")
                
                st.markdown(
                    f'<span class="timestamp-badge">⏱ Start: {top_rec["recommended_timestamp_str"]} (Jump to {start_seconds}s)</span> '
                    f'<span class="confidence-badge">🎯 {top_rec["confidence_percent"]}% Match</span>',
                    unsafe_allow_html=True
                )
                
                st.markdown(f"**Why this video:** {top_rec['why_recommended']}")
                
                st.markdown("**Transcript Context at Timestamp:**")
                st.markdown(f'<div class="snippet-box">"{top_rec["matched_text"]}"</div>', unsafe_allow_html=True)

                if top_rec.get("other_timestamps"):
                    st.markdown("**Other mentions in this lecture:**")
                    for ts in top_rec["other_timestamps"]:
                        st.markdown(f"- ⏱ **{ts['start_formatted']}**: *{ts['snippet']}*")

            # Alternate Recommendations
            alternates = rec_result.get("alternates", [])
            if alternates:
                st.markdown("---")
                st.markdown("### 📚 Other Relevant Lectures")
                alt_cols = st.columns(len(alternates))
                for idx, alt in enumerate(alternates):
                    with alt_cols[idx]:
                        st.markdown(f"""
                        <div class="alt-card">
                            <h4 style="margin:0 0 8px 0; color:#60A5FA;">{alt['video_title']}</h4>
                            <p style="margin:0 0 8px 0; color:#10B981; font-weight:600;">⏱ Timestamp: {alt['recommended_timestamp_str']}</p>
                            <p style="margin:0 0 8px 0; color:#A78BFA; font-weight:600;">🎯 Match: {alt['confidence_percent']}%</p>
                            <p style="font-size:0.85rem; color:#94A3B8; margin:0;">"{alt['preview_snippet']}"</p>
                        </div>
                        """, unsafe_allow_html=True)

with tab_library:
    st.markdown("### 📂 Video Collection & Transcripts Explorer")
    st.caption("Inspect all discovered video lectures, their extracted transcripts, and metadata.")

    video_files = [
        f for f in config.VIDEOS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS
    ] if config.VIDEOS_DIR.exists() else []

    if not video_files:
        st.info("No video files found in the `Videos` directory.")
    else:
        st.write(f"Total videos in folder: **{len(video_files)}**")
        
        for vf in video_files:
            video_stem = vf.stem
            clean_title = config.clean_video_title(vf.name)
            is_indexed = video_stem in stats.get("indexed_video_stems", [])
            
            with st.expander(f"{'✅' if is_indexed else '⏳'} {clean_title} ({vf.name})"):
                col_meta1, col_meta2 = st.columns([1, 2])
                with col_meta1:
                    st.write(f"**Filename:** `{vf.name}`")
                    st.write(f"**Size:** `{round(vf.stat().st_size / (1024*1024), 2)} MB`")
                    st.write(f"**Status:** {'Indexed in ChromaDB' if is_indexed else 'Not indexed yet'}")
                    
                    audio_cand = config.AUDIOS_DIR / f"{video_stem}.mp3"
                    if audio_cand.exists():
                        st.audio(str(audio_cand))
                
                with col_meta2:
                    transcript_cand = config.TRANSCRIPTS_DIR / f"{video_stem}.json"
                    if transcript_cand.exists():
                        with open(transcript_cand, "r", encoding="utf-8") as tf:
                            tdata = json.load(tf)
                        st.write(f"**Total Speech Segments:** {len(tdata.get('segments', []))}")
                        
                        # Show sample segments
                        seg_preview = tdata.get("segments", [])[:8]
                        for s in seg_preview:
                            st.markdown(f"- `[{config.format_timestamp(s['start'])} - {config.format_timestamp(s['end'])}]`: {s['text']}")
                        if len(tdata.get("segments", [])) > 8:
                            st.caption(f"... and {len(tdata.get('segments', [])) - 8} more segments")
                    else:
                        st.info("Transcript not generated yet. Click 'Run Auto-Indexing Pipeline' to transcribe.")
