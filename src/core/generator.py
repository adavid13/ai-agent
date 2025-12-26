"""
Answer generation using LLM with retrieved context.
"""

from typing import List, Tuple

from core.llm_client import LLMClient
from models.schemas import RetrievedContext


class AnswerGenerator:
    """Generates answers using LLM with retrieved context."""
    
    def __init__(self):
        self.llm = LLMClient()
    
    def _build_context_string(self, contexts: List[RetrievedContext]) -> str:
        """Build formatted context string with source references."""
        context_parts = []
        for i, ctx in enumerate(contexts, 1):
            context_parts.append(
                f"[Source {i}] (File: {ctx.source_filename})\n{ctx.content}"
            )
        return "\n\n---\n\n".join(context_parts)
    
    def generate_answer(
        self, 
        question: str, 
        contexts: List[RetrievedContext]
    ) -> Tuple[str, bool]:
        """
        Generate an answer based on retrieved contexts.
        
        Returns: (answer, abstained)
        """
        if not contexts:
            return "I cannot answer this question as I found no relevant information in the documents.", True
        
        context_string = self._build_context_string(contexts)
        
        system_prompt = """You are a precise document Q&A assistant. Your job is to answer questions based ONLY on the provided source documents.

CRITICAL RULES:
1. ONLY use information explicitly stated in the sources
2. Always cite your sources using [Source N] format
3. If the sources don't contain enough information, say "Based on the available documents, I cannot fully answer this question"
4. NEVER make up information or infer beyond what's explicitly stated
5. If sources contain conflicting information, acknowledge the conflict
6. Be specific and quote directly when possible"""

        user_prompt = f"""SOURCES:
{context_string}

QUESTION: {question}

Provide a comprehensive answer using ONLY the information from the sources above. Cite each piece of information with [Source N]."""

        answer = self.llm.generate(
            prompt=user_prompt,
            system=system_prompt,
            temperature=0.1,
            # max_completion_tokens=1000
        )
        
        # Check if the model abstained
        abstention_phrases = [
            "cannot answer", "cannot fully answer", "no relevant information",
            "not mentioned in", "not found in", "doesn't contain",
            "does not contain", "no information", "unable to answer"
        ]
        abstained = any(phrase in answer.lower() for phrase in abstention_phrases)
        
        return answer, abstained
    
    def extract_claims(self, answer: str) -> List[str]:
        """Extract atomic claims from an answer."""
        prompt = f"""Extract all factual claims from the following answer.
Return each claim as a separate line. Be atomic - each claim should express one fact.
Exclude meta-statements like "according to the sources" - just the actual claims.

ANSWER:
{answer}

CLAIMS (one per line):"""

        response = self.llm.generate(
            prompt=prompt,
            temperature=0.0,
        )
        
        claims = response.strip().split('\n')
        # Clean up claims
        cleaned = []
        for c in claims:
            c = c.strip().lstrip('- •0123456789.').strip()
            if c and len(c) > 10:  # Filter out very short/empty lines
                cleaned.append(c)
        return cleaned