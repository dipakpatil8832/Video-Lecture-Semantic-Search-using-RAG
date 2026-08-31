from typing import List, Dict, Any, Optional
from pathlib import Path
import config
from vector_store import VideoVectorStore

class VideoRecommender:
    def __init__(self, vector_store: Optional[VideoVectorStore] = None):
        self.vector_store = vector_store or VideoVectorStore()

    def find_video_path(self, video_stem: str) -> Optional[Path]:
        """Finds the actual video file path in VIDEOS_DIR matching the video stem."""
        for ext in config.SUPPORTED_VIDEO_EXTENSIONS:
            candidate = config.VIDEOS_DIR / f"{video_stem}{ext}"
            if candidate.exists():
                return candidate
        # Fallback search by stem
        for f in config.VIDEOS_DIR.iterdir():
            if f.is_file() and f.stem == video_stem:
                return f
        return None

    def recommend(self, query: str, top_k_chunks: int = 25, top_k_videos: int = 5) -> Dict[str, Any]:
        """
        Takes a user's topic query, embeds it, queries ChromaDB,
        and ranks video lectures to pinpoint the exact best video and timestamp.
        """
        query = query.strip()
        if not query:
            return {
                "query": query,
                "top_recommendation": None,
                "alternates": [],
                "total_matches": 0,
                "message": "Query is empty."
            }

        matches = self.vector_store.query(query, n_results=top_k_chunks)
        if not matches:
            return {
                "query": query,
                "top_recommendation": None,
                "alternates": [],
                "total_matches": 0,
                "message": "No matching videos found in database. Please index your videos first."
            }

        # Group matches by video_stem
        video_groups: Dict[str, List[Dict[str, Any]]] = {}
        for m in matches:
            meta = m.get("metadata") or {}
            stem = meta.get("video_stem", "")
            if not stem:
                # Fallback: extract stem from chunk_id if possible
                chunk_id = m.get("chunk_id", "")
                stem = chunk_id.rsplit("_chunk_", 1)[0] if "_chunk_" in chunk_id else "unknown"
            
            if stem not in video_groups:
                video_groups[stem] = []
            video_groups[stem].append(m)

        # Score and rank each video
        ranked_videos = []
        for stem, group_chunks in video_groups.items():
            # Sort group chunks by similarity descending
            group_chunks.sort(key=lambda x: x.get("similarity", 0.0), reverse=True)
            best_chunk = group_chunks[0]
            max_sim = best_chunk.get("similarity", 0.0)
            best_meta = best_chunk.get("metadata") or {}
            
            # Average similarity of top-3 matching chunks in this video
            top_3_sims = [c.get("similarity", 0.0) for c in group_chunks[:3]]
            avg_top_sim = sum(top_3_sims) / len(top_3_sims) if top_3_sims else max_sim
            
            # Aggregate score (70% peak match + 30% topic coverage)
            composite_score = round(max_sim * 0.70 + avg_top_sim * 0.30, 4)
            
            video_path = self.find_video_path(stem)
            
            # Collect secondary timestamps for this video
            other_timestamps = []
            best_start = float(best_meta.get("start_time", 0.0))
            for c in group_chunks[1:4]:
                c_meta = c.get("metadata") or {}
                c_start = float(c_meta.get("start_time", 0.0))
                if abs(c_start - best_start) > 20:
                    other_timestamps.append({
                        "start_time": c_start,
                        "start_formatted": str(c_meta.get("start_formatted", config.format_timestamp(c_start))),
                        "end_formatted": str(c_meta.get("end_formatted", config.format_timestamp(float(c_meta.get("end_time", c_start + 30))))),
                        "similarity": c.get("similarity", 0.0),
                        "snippet": str(c_meta.get("preview", ""))
                    })

            video_title = best_meta.get("video_title") or config.clean_video_title(stem)
            start_formatted = best_meta.get("start_formatted") or config.format_timestamp(best_start)
            end_formatted = best_meta.get("end_formatted") or config.format_timestamp(float(best_meta.get("end_time", best_start + 30)))
            matched_doc = best_chunk.get("document", "")
            preview = best_meta.get("preview") or matched_doc[:120]

            ranked_videos.append({
                "video_stem": stem,
                "video_title": video_title,
                "video_path": str(video_path) if video_path else None,
                "video_filename": video_path.name if video_path else f"{stem}.mp4",
                "composite_score": composite_score,
                "peak_similarity": max_sim,
                "confidence_percent": round(composite_score * 100, 1),
                "recommended_timestamp": best_start,
                "recommended_timestamp_str": start_formatted,
                "end_timestamp_str": end_formatted,
                "matched_text": matched_doc,
                "preview_snippet": preview,
                "all_matching_chunks_count": len(group_chunks),
                "other_timestamps": other_timestamps
            })

        # Rank candidate videos by composite score descending
        ranked_videos.sort(key=lambda x: x["composite_score"], reverse=True)

        top_video = ranked_videos[0] if ranked_videos else None
        alternates = ranked_videos[1:top_k_videos] if len(ranked_videos) > 1 else []

        # Create user-friendly explanation
        if top_video:
            top_video["why_recommended"] = (
                f"Video '{top_video['video_title']}' has a high relevance score of "
                f"{top_video['confidence_percent']}% for '{query}'. The key explanation starts at "
                f"{top_video['recommended_timestamp_str']} ({top_video['recommended_timestamp']}s)."
            )

        return {
            "query": query,
            "top_recommendation": top_video,
            "alternates": alternates,
            "total_matches": len(matches)
        }
