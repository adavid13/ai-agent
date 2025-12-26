# core/faithfulness.py
"""
Faithfulness checking for generated answers.
"""

from typing import List, Tuple
import re

from core.llm_client import LLMClient
from models.schemas import RetrievedContext, Claim, FaithfulnessScore
from config import config


class FaithfulnessChecker:
    """
    Checks and scores the faithfulness of generated answers.
    
    Implements multiple strategies:
    1. Citation coverage - Are all claims backed by citations?
    2. NLI entailment - Does the source text entail the claims?
    3. Claim verification - Check each atomic claim against sources
    4. Confidence scoring - LLM self-assessment
    """
    
    def __init__(self):
        self.llm = LLMClient()
    
    def check_citation_coverage(
        self, 
        answer: str, 
        num_sources: int
    ) -> Tuple[float, List[str]]:
        """
        Check if claims in the answer are properly cited.
        Returns: (coverage_score, list of uncited claims)
        """
        citations = set(re.findall(r'\[Source \d+\]', answer))
        
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        uncited = []
        cited_count = 0
        
        skip_phrases = [
            'based on', 'according to', 'the sources', 'cannot answer',
            'cannot fully', 'no information', 'not mentioned'
        ]
        
        for sentence in sentences:
            if any(skip in sentence.lower() for skip in skip_phrases):
                continue
            
            if re.search(r'\[Source \d+\]', sentence):
                cited_count += 1
            elif len(sentence.split()) > 5:
                uncited.append(sentence)
        
        total_statements = cited_count + len(uncited)
        if total_statements == 0:
            return 1.0, []
        
        coverage = cited_count / total_statements
        return coverage, uncited
    
    def check_nli_entailment(
        self, 
        answer: str, 
        contexts: List[RetrievedContext]
    ) -> Tuple[float, List[str]]:
        """
        Use LLM as NLI model to check if sources entail the answer.
        Returns: (entailment_score, list of issues)
        """
        combined_sources = "\n\n".join([c.content for c in contexts])
        
        prompt = f"""You are an NLI (Natural Language Inference) judge.
Analyze if the ANSWER is fully supported by the SOURCES.

SOURCES:
{combined_sources}

ANSWER:
{answer}

For each statement in the answer, classify as:
- ENTAILED: Directly supported by sources
- NEUTRAL: Not mentioned in sources (potential hallucination)
- CONTRADICTED: Conflicts with sources

Respond in JSON format:
{{
    "entailed_statements": ["statement1", "statement2"],
    "neutral_statements": ["statement3"],
    "contradicted_statements": ["statement4"],
    "overall_entailment_score": 0.85
}}"""

        try:
            result = self.llm.generate_json(prompt, temperature=0.0)
            
            # Handle if result is a list
            if isinstance(result, list):
                result = result[0] if result else {}
            
            score = result.get("overall_entailment_score", 0.5)
            if isinstance(score, str):
                try:
                    score = float(score)
                except:
                    score = 0.5
            
            issues = result.get("neutral_statements", []) + result.get("contradicted_statements", [])
            if not isinstance(issues, list):
                issues = []
            
            return float(score), issues
        except Exception as e:
            print(f"⚠️ NLI check failed: {e}")
            return 0.5, []
    
    def verify_claims(
        self, 
        claims: List[str], 
        contexts: List[RetrievedContext]
    ) -> List[Claim]:
        """Verify each claim against the source documents."""
        if not claims:
            return []
        
        combined_sources = "\n\n".join([
            f"[Source {i+1}]: {c.content}" 
            for i, c in enumerate(contexts)
        ])
        
        verified_claims = []
        
        for i, claim_text in enumerate(claims[:config.max_claims_to_verify]):
            prompt = f"""Verify if this claim is supported by the sources.

SOURCES:
{combined_sources}

CLAIM: {claim_text}

Respond with a JSON object (not an array):
{{
    "is_supported": true,
    "confidence": 0.9,
    "supporting_sources": [1, 2],
    "evidence": "quote or explanation"
}}"""

            try:
                result = self.llm.generate_json(prompt, temperature=0.0)
                
                # Handle case where result is a list
                if isinstance(result, list):
                    result = result[0] if result else {}
                
                # Handle nested structures
                if not isinstance(result, dict):
                    result = {"is_supported": False, "confidence": 0.0, "evidence": str(result)}
                
                # Safely extract values with defaults
                is_supported = result.get("is_supported", False)
                if isinstance(is_supported, str):
                    is_supported = is_supported.lower() in ("true", "yes", "1")
                
                confidence = result.get("confidence", 0.0)
                if isinstance(confidence, str):
                    try:
                        confidence = float(confidence)
                    except:
                        confidence = 0.0
                
                evidence = result.get("evidence", "")
                if not isinstance(evidence, str):
                    evidence = str(evidence)
                
                verified_claims.append(Claim(
                    claim_id=i,
                    text=claim_text,
                    supporting_evidence=[evidence],
                    is_supported=bool(is_supported),
                    confidence=float(confidence)
                ))
                
            except Exception as e:
                print(f"⚠️ Claim verification failed for claim {i}: {e}")
                verified_claims.append(Claim(
                    claim_id=i,
                    text=claim_text,
                    is_supported=None,
                    confidence=0.0
                ))
        
        return verified_claims
    
    def get_confidence_score(
        self, 
        question: str, 
        answer: str, 
        contexts: List[RetrievedContext]
    ) -> Tuple[float, List[str]]:
        """Ask the LLM to self-assess its confidence."""
        combined_sources = "\n\n".join([c.content for c in contexts])
        
        prompt = f"""Assess confidence in this answer based on the sources.

QUESTION: {question}

SOURCES:
{combined_sources}

ANSWER:
{answer}

Rate confidence and identify uncertain parts.
Respond in JSON:
{{
    "confidence_score": 0.85,
    "high_confidence_parts": ["part1"],
    "low_confidence_parts": ["part2"],
    "reasoning": "why"
}}"""

        try:
            result = self.llm.generate_json(prompt, temperature=0.0)
            
            # Handle if result is a list
            if isinstance(result, list):
                result = result[0] if result else {}
            
            score = result.get("confidence_score", 0.5)
            if isinstance(score, str):
                try:
                    score = float(score)
                except:
                    score = 0.5
            
            low_parts = result.get("low_confidence_parts", [])
            if not isinstance(low_parts, list):
                low_parts = []
            
            return float(score), low_parts
        except Exception as e:
            print(f"⚠️ Confidence check failed: {e}")
            return 0.5, []
    
    def compute_faithfulness_score(
        self,
        question: str,
        answer: str,
        contexts: List[RetrievedContext],
        claims: List[str]
    ) -> FaithfulnessScore:
        """Compute comprehensive faithfulness score."""
        # 1. Citation coverage
        citation_coverage, uncited = self.check_citation_coverage(answer, len(contexts))
        
        # 2. NLI entailment
        nli_score, nli_issues = self.check_nli_entailment(answer, contexts)
        
        # 3. Claim verification
        verified_claims = self.verify_claims(claims, contexts)
        supported_claims = [c for c in verified_claims if c.is_supported]
        claim_support_ratio = len(supported_claims) / len(verified_claims) if verified_claims else 1.0
        
        # 4. Confidence score
        confidence, low_confidence_parts = self.get_confidence_score(question, answer, contexts)
        
        # 5. Aggregate score
        overall_score = (
            0.2 * citation_coverage +
            0.3 * nli_score +
            0.3 * claim_support_ratio +
            0.2 * confidence
        )
        
        # Collect issues
        unsupported = [c.text for c in verified_claims if c.is_supported is False]
        
        # Generate warnings
        warnings = []
        if citation_coverage < 0.5:
            warnings.append("Low citation coverage - many claims are not cited")
        if nli_score < 0.6:
            warnings.append("NLI check found potentially unsupported statements")
        if claim_support_ratio < 0.7:
            warnings.append("Some claims could not be verified against sources")
        if confidence < 0.6:
            warnings.append("Low model confidence in the answer")
        
        return FaithfulnessScore(
            overall_score=round(overall_score, 3),
            citation_coverage=round(citation_coverage, 3),
            nli_entailment_score=round(nli_score, 3),
            claim_support_ratio=round(claim_support_ratio, 3),
            confidence_score=round(confidence, 3),
            claims=verified_claims,
            unsupported_claims=unsupported,
            potential_hallucinations=nli_issues,
            warnings=warnings
        )