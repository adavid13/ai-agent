"""
Main QA Agent orchestrating all components.
"""

from typing import List, Optional
import time

from core.document_processor import DocumentProcessor
from core.vector_store import VectorStore
from core.generator import AnswerGenerator
from core.faithfulness import FaithfulnessChecker
from core.query_rewriter import QueryRewriter
from models.schemas import (
    AnswerResponse, DocumentMetadata, FaithfulnessScore, RetrievedContext
)
from config import config


class DocumentQAAgent:
    """
    Main QA Agent that orchestrates document processing,
    retrieval, generation, and faithfulness checking.
    """
    
    def __init__(self):
        print(f"🤖 Initializing Document QA Agent")
        print(f"   LLM: {config.llm_description}")
        print(f"   Embeddings: {config.embedding_model}")
        
        self.doc_processor = DocumentProcessor(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        self.vector_store = VectorStore()
        self.generator = AnswerGenerator()
        self.faithfulness_checker = FaithfulnessChecker()
        self.query_rewriter = QueryRewriter()
        self.ingested_docs: List[DocumentMetadata] = []
    
    def ingest_documents(self, file_paths: List[str]) -> List[DocumentMetadata]:
        """Ingest multiple Word documents."""
        print(f"📚 Ingesting {len(file_paths)} documents...")
        
        metadata_list, chunks = self.doc_processor.process_multiple_documents(file_paths)
        
        if chunks:
            num_added = self.vector_store.add_chunks(chunks)
            print(f"✓ Added {num_added} chunks to vector store")
        
        self.ingested_docs.extend(metadata_list)
        return metadata_list
    
    def _retrieve_with_rewrites(
        self, 
        question: str, 
        top_k: int
    ) -> List[RetrievedContext]:
        """Retrieve using query rewrites for better recall."""
        query_variants = self.query_rewriter.rewrite(question)
        print(f"🔍 Searching with {len(query_variants)} query variants:")
        for v in query_variants:
            print(f"   • {v}")
        
        quotes = self.query_rewriter.extract_quotes(question)
        if quotes:
            query_variants.extend(quotes)
            print(f"   • [extracted] {quotes}")
        
        all_contexts = []
        seen_chunks = set()
        
        for variant in query_variants:
            results = self.vector_store.search_hybrid(variant, top_k=top_k)
            for ctx in results:
                if ctx.chunk_id not in seen_chunks:
                    all_contexts.append(ctx)
                    seen_chunks.add(ctx.chunk_id)
        
        all_contexts.sort(key=lambda x: x.similarity_score, reverse=True)
        return all_contexts[:top_k]
    
    def ask(
        self, 
        question: str,
        top_k: Optional[int] = None,
        require_high_confidence: bool = False,
        use_query_rewriting: bool = True
    ) -> AnswerResponse:
        """Answer a question about the ingested documents."""
        start_time = time.time()
        top_k = top_k or config.top_k
        
        # 1. Retrieve
        if use_query_rewriting:
            contexts = self._retrieve_with_rewrites(question, top_k)
        else:
            contexts = self.vector_store.search_hybrid(query=question, top_k=top_k)
        
        if not contexts:
            return AnswerResponse(
                question=question,
                answer="I could not find any relevant information in the documents to answer this question.",
                sources=[],
                faithfulness=FaithfulnessScore(
                    overall_score=1.0,
                    citation_coverage=1.0,
                    nli_entailment_score=1.0,
                    claim_support_ratio=1.0,
                    confidence_score=1.0
                ),
                answered_from_sources=False,
                abstained=True,
                processing_time_ms=(time.time() - start_time) * 1000
            )
        
        # 2. Generate
        answer, abstained = self.generator.generate_answer(question, contexts)
        
        # 3. Extract claims
        claims = self.generator.extract_claims(answer) if not abstained else []
        
        # 4. Check faithfulness
        faithfulness = self.faithfulness_checker.compute_faithfulness_score(
            question=question,
            answer=answer,
            contexts=contexts,
            claims=claims
        )
        
        # 5. Add warnings if needed
        if require_high_confidence and faithfulness.overall_score < config.confidence_threshold:
            answer = (
                f"I found some relevant information but my confidence is low "
                f"(score: {faithfulness.overall_score:.2f}). "
                f"Please verify the following tentative answer:\n\n{answer}"
            )
            faithfulness.warnings.append("Low confidence - answer may be unreliable")
        
        processing_time = (time.time() - start_time) * 1000
        
        return AnswerResponse(
            question=question,
            answer=answer,
            sources=contexts,
            faithfulness=faithfulness,
            answered_from_sources=True,
            abstained=abstained,
            processing_time_ms=round(processing_time, 2)
        )
    
    def get_status(self) -> dict:
        """Get agent status and statistics."""
        store_stats = self.vector_store.get_collection_stats()
        return {
            "status": "ready",
            "llm_backend": "local" if config.is_local else "cloud",
            "llm_description": config.llm_description,
            "embedding_model": config.embedding_model,
            "ingested_documents": len(self.ingested_docs),
            "total_chunks": store_stats["total_chunks"],
            "documents": [
                {"filename": d.filename, "chunks": d.total_chunks}
                for d in self.ingested_docs
            ]
        }