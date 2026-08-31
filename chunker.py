from typing import List, Dict, Any
import config

def create_timestamped_chunks(
    transcript_data: Dict[str, Any],
    window_seconds: float = config.CHUNK_WINDOW_SECONDS,
    overlap_seconds: float = config.CHUNK_OVERLAP_SECONDS,
    min_chars: int = config.MIN_CHUNK_CHAR_LEN
) -> List[Dict[str, Any]]:
    """
    Groups contiguous speech segments into timestamp-aligned semantic chunks
    with sliding window overlap. Preserves exact start and end timestamps.
    """
    segments = transcript_data.get("segments", [])
    if not segments:
        return []

    video_stem = transcript_data.get("video_stem", "unknown")
    video_title = transcript_data.get("video_title", config.clean_video_title(video_stem))
    
    chunks = []
    num_segments = len(segments)
    start_idx = 0
    chunk_index = 0
    stride_step = max(1.0, window_seconds - overlap_seconds)

    while start_idx < num_segments:
        current_start_time = segments[start_idx]["start"]
        target_end_time = current_start_time + window_seconds
        
        current_texts = []
        end_idx = start_idx
        actual_end_time = current_start_time

        while end_idx < num_segments:
            seg = segments[end_idx]
            current_texts.append(seg["text"].strip())
            actual_end_time = seg["end"]
            
            # If we've surpassed the window duration and have accumulated reasonable text
            if actual_end_time >= target_end_time and len(" ".join(current_texts)) >= min_chars:
                break
            end_idx += 1

        # Prevent out-of-bounds index
        end_idx = min(end_idx, num_segments - 1)
        actual_end_time = segments[end_idx]["end"]
        combined_text = " ".join(current_texts).strip()

        if len(combined_text) >= min_chars:
            chunk_id = f"{video_stem}_chunk_{chunk_index:04d}"
            chunks.append({
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "video_stem": video_stem,
                "video_title": video_title,
                "start_time": round(current_start_time, 2),
                "end_time": round(actual_end_time, 2),
                "start_formatted": config.format_timestamp(current_start_time),
                "end_formatted": config.format_timestamp(actual_end_time),
                "duration_seconds": round(actual_end_time - current_start_time, 2),
                "text": combined_text,
                "preview": combined_text[:120] + ("..." if len(combined_text) > 120 else "")
            })
            chunk_index += 1

        # Advance start_idx to the next segment after stride_step
        next_start_time = current_start_time + stride_step
        advanced = False
        for next_idx in range(start_idx + 1, num_segments):
            if segments[next_idx]["start"] >= next_start_time:
                start_idx = next_idx
                advanced = True
                break
                
        if not advanced:
            # Reached end or cannot advance further
            if start_idx == num_segments - 1:
                break
            start_idx += 1

    return chunks
