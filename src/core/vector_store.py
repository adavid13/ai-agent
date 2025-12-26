"""
Vector store for document embeddings and similarity search.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import re

from models.schemas import TextChunk, RetrievedContext
from config import config


class VectorStore:
    """Manages document embeddings and similarity search."""
    
    def __init__(
        self, 
        collection_name: str = None,
        persist_directory: str = None,
        embedding_model: str = None
    ):
        self.collection_name = collection_name or config.collection_name
        self.persist_directory = persist_directory or config.persist_directory
        
        # Initialize embedding model
        model_name = embedding_model or config.embedding_model
        print(f"📐 Loading embedding model: {model_name}")
        self.embedder = SentenceTransformer(model_name, trust_remote_code=True)
        self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
        print(f"   Dimensions: {self.embedding_dim}")
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self._init_collection()
    
    def _init_collection(self):
        """Initialize or get existing collection."""
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✓ Collection: {self.collection_name} ({self.collection.count()} chunks)")
        except Exception as e:
            print(f"⚠️ Collection error: {e}, creating new collection")
            try:
                self.client.delete_collection(self.collection_name)
            except:
                pass
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
    
    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """Add text chunks to the vector store."""
        if not chunks:
            return 0
        
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [
            {
                "doc_id": chunk.doc_id,
                "filename": chunk.metadata.get("filename", "unknown"),
                "chunk_index": chunk.metadata.get("chunk_index", 0),
                "start_char": chunk.start_char,
                "end_char": chunk.end_char
            }
            for chunk in chunks
        ]
        
        # Generate embeddings
        embeddings = self.embedder.encode(documents).tolist()
        
        # Upsert to collection
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        return len(chunks)
    
    def search(
        self, 
        query: str, 
        top_k: int = None,
        similarity_threshold: float = None
    ) -> List[RetrievedContext]:
        """Search for relevant chunks."""
        top_k = top_k or config.top_k
        threshold = similarity_threshold or config.similarity_threshold
        
        query_embedding = self.embedder.encode([query]).tolist()
        
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        contexts = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]
            similarity = 1 - distance
            
            if similarity >= threshold:
                contexts.append(RetrievedContext(
                    chunk_id=results['ids'][0][i],
                    doc_id=results['metadatas'][0][i]['doc_id'],
                    content=results['documents'][0][i],
                    similarity_score=similarity,
                    source_filename=results['metadatas'][0][i]['filename']
                ))
        
        return contexts
    
    def search_hybrid(
        self, 
        query: str, 
        top_k: int = None,
        similarity_threshold: float = None,
        keyword_boost: float = 0.3
    ) -> List[RetrievedContext]:
        """Hybrid search: semantic similarity + keyword matching."""
        top_k = top_k or config.top_k
        threshold = similarity_threshold or config.similarity_threshold
        
        # Get more candidates from semantic search
        candidates = self.search(query, top_k=top_k * 3, similarity_threshold=0.0)
        
        # Extract keywords from query
        words = query.split()
        keywords = []
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word)
            if clean_word:
                keywords.append(clean_word.lower())
                if clean_word[0].isupper():
                    keywords.append(clean_word)
        
        # Boost scores based on keyword matches
        boosted_results = []
        for ctx in candidates:
            content = ctx.content
            content_lower = content.lower()
            
            keyword_matches = 0
            for kw in keywords:
                if kw.lower() in content_lower:
                    keyword_matches += 1
                    if kw in content:
                        keyword_matches += 0.5
            
            keyword_score = keyword_matches / len(keywords) if keywords else 0
            boosted_score = ctx.similarity_score + (keyword_boost * keyword_score)
            
            boosted_results.append((boosted_score, ctx))
        
        # Re-rank
        boosted_results.sort(key=lambda x: x[0], reverse=True)
        
        # Return top_k
        final_results = []
        for score, ctx in boosted_results[:top_k]:
            ctx.similarity_score = min(score, 1.0)
            if ctx.similarity_score >= threshold:
                final_results.append(ctx)
        
        return final_results
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the collection."""
        return {
            "collection_name": self.collection_name,
            "total_chunks": self.collection.count(),
        }
    
    def clear(self):
        """Clear all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self._init_collection()