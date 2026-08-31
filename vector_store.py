import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import config

class LocalSentenceTransformerEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    Embedding function wrapper for SentenceTransformers to work seamlessly with ChromaDB.
    Runs 100% locally and free.
    """
    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        print(f"Loading local embedding model '{model_name}'...")
        self.model = SentenceTransformer(model_name)

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        embeddings = self.model.encode(
            input,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

class VideoVectorStore:
    def __init__(
        self,
        persist_directory: Path = config.CHROMA_DIR,
        collection_name: str = config.CHROMA_COLLECTION_NAME,
        model_name: str = config.EMBEDDING_MODEL_NAME
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.embedding_fn = LocalSentenceTransformerEmbeddingFunction(model_name=model_name)
        
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Inserts or updates timestamped chunks in ChromaDB.
        """
        if not chunks:
            return 0

        ids = [chunk["chunk_id"] for chunk in chunks]
        # Include lecture title and context in document text for higher semantic precision
        documents = [
            f"Lecture: {chunk.get('video_title', '')}\nContent: {chunk.get('text', '')}"
            for chunk in chunks
        ]
        metadatas = [
            {
                "chunk_id": chunk["chunk_id"],
                "chunk_index": int(chunk.get("chunk_index", 0)),
                "video_stem": str(chunk.get("video_stem", "")),
                "video_title": str(chunk.get("video_title", "")),
                "start_time": float(chunk.get("start_time", 0.0)),
                "end_time": float(chunk.get("end_time", 0.0)),
                "start_formatted": str(chunk.get("start_formatted", "00:00")),
                "end_formatted": str(chunk.get("end_formatted", "00:00")),
                "duration_seconds": float(chunk.get("duration_seconds", 0.0)),
                "preview": str(chunk.get("preview", ""))
            }
            for chunk in chunks
        ]

        # Upsert in batches of 250 to avoid any batch limits
        batch_size = 250
        for i in range(0, len(ids), batch_size):
            self.collection.upsert(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size]
            )

        return len(chunks)

    def query(
        self,
        query_text: str,
        n_results: int = 15,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs cosine similarity search for query_text.
        Returns sorted list of matches with similarity score (0.0 to 1.0) and metadata.
        """
        if self.collection.count() == 0:
            return []

        # Ensure n_results does not exceed collection count
        actual_k = min(n_results, self.collection.count())
        if actual_k <= 0:
            return []

        results = self.collection.query(
            query_texts=[query_text],
            n_results=actual_k,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        formatted_matches = []
        if results and results.get("ids") and results["ids"][0]:
            ids = results["ids"][0]
            docs = results["documents"][0] if results.get("documents") else [""] * len(ids)
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)

            for chunk_id, doc, meta, dist in zip(ids, docs, metas, distances):
                # Cosine distance: 0 is identical, 2 is opposite.
                # Cosine similarity = 1 - distance
                similarity = max(0.0, min(1.0, 1.0 - (dist if dist is not None else 1.0)))
                safe_meta = meta if isinstance(meta, dict) and meta is not None else {}
                formatted_matches.append({
                    "chunk_id": chunk_id,
                    "document": doc or "",
                    "metadata": safe_meta,
                    "distance": dist if dist is not None else 0.0,
                    "similarity": round(similarity, 4),
                    "match_percentage": round(similarity * 100, 1)
                })

        return formatted_matches

    def get_indexed_video_stems(self) -> Set[str]:
        """Returns set of all unique video stems currently indexed."""
        if self.collection.count() == 0:
            return set()
        
        all_records = self.collection.get(include=["metadatas"])
        if not all_records or not all_records.get("metadatas"):
            return set()

        stems = {meta["video_stem"] for meta in all_records["metadatas"] if meta and "video_stem" in meta}
        return stems

    def delete_video(self, video_stem: str) -> None:
        """Deletes all chunks belonging to a specific video."""
        self.collection.delete(where={"video_stem": video_stem})

    def get_stats(self) -> Dict[str, Any]:
        """Returns collection size and statistics."""
        total_chunks = self.collection.count()
        indexed_videos = self.get_indexed_video_stems()
        return {
            "total_chunks": total_chunks,
            "total_videos": len(indexed_videos),
            "indexed_video_stems": list(indexed_videos)
        }
