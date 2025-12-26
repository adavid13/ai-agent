"""
Query rewriting for improved retrieval.
"""

import re
from typing import List

from core.llm_client import LLMClient


class QueryRewriter:
    """Rewrites natural questions to be more retrieval-friendly."""
    
    def __init__(self):
        self.llm = LLMClient()
    
    def rewrite(self, question: str) -> List[str]:
        """
        Rewrite a question into multiple retrieval-friendly versions.
        Returns the original + rewritten versions.
        """
        prompt = f"""You are helping improve search for a document QA system.

The user asked: "{question}"

Rewrite this into 3 different versions that would better match text in a document:

1. Convert any quoted speech to how it might appear in narrative
2. Extract the key searchable phrase or quote
3. Rephrase as a statement that might appear in the document

Return ONLY the 3 rewritten queries, one per line, no numbering or explanation."""

        try:
            response = self.llm.generate(
                prompt=prompt,
                temperature=0.3,
                # max_completion_tokens=200
            )
            
            rewrites = response.strip().split('\n')
            rewrites = [q.strip().lstrip('123.-) ').strip() for q in rewrites if q.strip()]
            
            return [question] + rewrites[:3]
            
        except Exception as e:
            print(f"⚠️ Query rewriting failed: {e}")
            return [question]
    
    def extract_quotes(self, question: str) -> List[str]:
        """Extract any quoted text from the question."""
        quotes = re.findall(r"['\"]([^'\"]+)['\"]", question)
        return quotes