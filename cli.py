import argparse
import sys
import json
from pathlib import Path

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import config
from pipeline import run_indexing_pipeline
from recommender import VideoRecommender
from vector_store import VideoVectorStore

def main():
    parser = argparse.ArgumentParser(
        description="RAG-Based Automated Python Video Recommendation System"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: index
    index_parser = subparsers.add_parser("index", help="Scan videos directory and run end-to-end indexing")
    index_parser.add_argument("--force", action="store_true", help="Force re-transcription and re-indexing")
    index_parser.add_argument("--use-groq", action="store_true", help="Use Groq Cloud Whisper API for faster transcription")
    index_parser.add_argument("--groq-key", type=str, default="", help="Groq API key")

    # Command: query
    query_parser = subparsers.add_parser("query", help="Query video database for a topic recommendation")
    query_parser.add_argument("topic", type=str, help="Topic to search (e.g., 'python list', 'string methods')")
    query_parser.add_argument("--top-k", type=int, default=3, help="Number of recommendations to return")

    # Command: stats
    stats_parser = subparsers.add_parser("stats", help="Display vector database and video library statistics")

    # Command: list
    list_parser = subparsers.add_parser("list", help="List all indexed video lectures")

    args = parser.parse_args()

    if args.command == "index":
        print("[*] Launching ingestion pipeline...")
        result = run_indexing_pipeline(
            use_groq=args.use_groq,
            groq_api_key=args.groq_key,
            force=args.force
        )
        print("\n================ Pipeline Complete ================")
        print(f"Total videos processed: {result.get('processed', 0)}")
        print(f"Total videos skipped (already up-to-date): {result.get('skipped', 0)}")
        print(f"Total chunks indexed: {result.get('total_chunks_added', 0)}")
        print(f"Current database totals: {result.get('db_stats', {})}")

    elif args.command == "query":
        query_topic = args.topic
        print(f"\n=======================================================")
        print(f"  Searching recommendations for: '{query_topic}'")
        print(f"=======================================================\n")
        
        recommender = VideoRecommender()
        res = recommender.recommend(query_topic, top_k_videos=args.top_k)

        top = res.get("top_recommendation")
        if not top:
            print("No matching video lectures found. Have you indexed your videos yet? Run: python cli.py index")
            sys.exit(0)

        print(f"[TOP RECOMMENDATION]")
        print(f"   > Title:     {top['video_title']}")
        print(f"   * Timestamp: {top['recommended_timestamp_str']} (Jump to second {top['recommended_timestamp']})")
        print(f"   * Match:     {top['confidence_percent']}% confidence")
        print(f"   * File:      {top['video_filename']}")
        print(f"   * Snippet:   \"{top['preview_snippet']}\"")
        print(f"\n[WHY THIS VIDEO]:")
        print(f"   {top['why_recommended']}")

        alternates = res.get("alternates", [])
        if alternates:
            print(f"\n[ALTERNATE RECOMMENDATIONS]:")
            for idx, alt in enumerate(alternates, 1):
                print(f"   {idx}. {alt['video_title']}")
                print(f"      * Timestamp: {alt['recommended_timestamp_str']} | Match: {alt['confidence_percent']}%")

    elif args.command == "stats" or args.command == "list":
        vs = VideoVectorStore()
        stats = vs.get_stats()
        print("\n================ Knowledge Base Stats ================")
        print(f"Indexed Videos: {stats['total_videos']}")
        print(f"Total Chunks:   {stats['total_chunks']}")
        print("\nVideo Titles in Index:")
        for stem in stats.get("indexed_video_stems", []):
            print(f" - {config.clean_video_title(stem)} ({stem})")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
