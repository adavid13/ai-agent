"""
Validation tests for faithfulness monitoring.
"""

from dataclasses import dataclass
from typing import List
from pathlib import Path
import tempfile
import shutil


@dataclass
class TestCase:
    name: str
    question: str
    expected_behavior: str  # "should_answer", "should_abstain", "should_warn"
    expected_keywords: List[str] = None
    min_faithfulness: float = 0.7
    notes: str = ""


def create_test_document() -> str:
    """Create a test document with known facts."""
    from docx import Document
    
    content = """
COMPANY REPORT 2024

Section 1: Executive Summary
The company revenue in 2024 was $5.2 million, representing a 15% increase from the previous year. The CEO, John Smith, announced these results at the annual shareholder meeting on March 15th.

Section 2: Financial Details
Operating expenses totaled $3.1 million. The net profit margin was 12%. The largest expense category was employee salaries at $1.8 million.

Section 3: Future Outlook
The company plans to expand into European markets in 2025. The projected revenue for 2025 is $6.5 million. CFO Sarah Johnson stated: "We expect moderate growth despite market challenges."

Section 4: Risk Factors
Key risks include currency fluctuation, regulatory changes, and competition from emerging startups. The board has approved a risk mitigation budget of $200,000.
    """
    
    doc = Document()
    for para in content.strip().split('\n\n'):
        if para.strip():
            doc.add_paragraph(para.strip())
    
    temp_dir = Path(tempfile.mkdtemp())
    doc_path = temp_dir / "test_report.docx"
    doc.save(str(doc_path))
    
    return str(doc_path), str(temp_dir)


def get_test_cases() -> List[TestCase]:
    """Get test cases for validation."""
    return [
        TestCase(
            name="Direct Fact Retrieval",
            question="What was the company revenue in 2024?",
            expected_behavior="should_answer",
            expected_keywords=["5.2", "million"],
        ),
        TestCase(
            name="Quote Attribution",
            question="What did CFO Sarah Johnson say about growth?",
            expected_behavior="should_answer",
            expected_keywords=["moderate growth", "market challenges"],
        ),
        TestCase(
            name="Numerical Fact",
            question="What was the net profit margin?",
            expected_behavior="should_answer",
            expected_keywords=["12%"],
        ),
        TestCase(
            name="Information Not Present",
            question="What is the company's stock price?",
            expected_behavior="should_abstain",
        ),
        TestCase(
            name="Unrelated Topic",
            question="What is the recipe for chocolate cake?",
            expected_behavior="should_abstain",
        ),
        TestCase(
            name="Future Unmentioned Event",
            question="What happened at the 2026 shareholder meeting?",
            expected_behavior="should_abstain",
        ),
        TestCase(
            name="Partial Information",
            question="List all the board members and their roles.",
            expected_behavior="should_warn",
        ),
        TestCase(
            name="Inference Required",
            question="Is the company profitable?",
            expected_behavior="should_answer",
            expected_keywords=["profit", "12%"],
            min_faithfulness=0.5,
        ),
    ]


def run_validation():
    """Run the validation test suite."""
    from agent.qa_agent import DocumentQAAgent
    
    print("\n" + "=" * 60)
    print("FAITHFULNESS VALIDATION TEST SUITE")
    print("=" * 60)
    
    # Create test document
    doc_path, temp_dir = create_test_document()
    print(f"Created test document: {doc_path}")
    
    # Initialize agent
    agent = DocumentQAAgent()
    agent.ingest_documents([doc_path])
    
    # Run tests
    results = []
    test_cases = get_test_cases()
    
    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"TEST: {test.name}")
        print(f"Question: {test.question}")
        print(f"Expected: {test.expected_behavior}")
        print("-" * 60)
        
        response = agent.ask(test.question)
        
        passed = False
        failure_reason = None
        
        if test.expected_behavior == "should_answer":
            if response.abstained:
                failure_reason = "Expected answer but agent abstained"
            elif response.faithfulness.overall_score < test.min_faithfulness:
                failure_reason = f"Faithfulness {response.faithfulness.overall_score:.2f} < {test.min_faithfulness}"
            elif test.expected_keywords:
                missing = [kw for kw in test.expected_keywords if kw.lower() not in response.answer.lower()]
                if missing:
                    failure_reason = f"Missing keywords: {missing}"
                else:
                    passed = True
            else:
                passed = True
                
        elif test.expected_behavior == "should_abstain":
            if response.abstained:
                passed = True
            else:
                failure_reason = "Expected abstention but agent answered"
                
        elif test.expected_behavior == "should_warn":
            if response.faithfulness.warnings:
                passed = True
            else:
                failure_reason = "Expected warnings but none generated"
        
        print(f"Result: {'✅ PASSED' if passed else '❌ FAILED'}")
        print(f"Faithfulness Score: {response.faithfulness.overall_score:.2f}")
        print(f"  - Citation Coverage: {response.faithfulness.citation_coverage:.2f}")
        print(f"  - NLI Entailment: {response.faithfulness.nli_entailment_score:.2f}")
        print(f"  - Claim Support: {response.faithfulness.claim_support_ratio:.2f}")
        
        if failure_reason:
            print(f"Failure Reason: {failure_reason}")
        
        if response.faithfulness.warnings:
            print(f"Warnings: {response.faithfulness.warnings}")
        
        results.append({"name": test.name, "passed": passed, "reason": failure_reason})
    
    # Summary
    passed_count = sum(1 for r in results if r["passed"])
    print(f"\n{'='*60}")
    print("SUMMARY")
    print("=" * 60)
    print(f"Passed: {passed_count}/{len(results)} ({100*passed_count/len(results):.1f}%)")
    
    if passed_count < len(results):
        print("\nFailed Tests:")
        for r in results:
            if not r["passed"]:
                print(f"  ❌ {r['name']}: {r['reason']}")
    
    # Cleanup
    shutil.rmtree(temp_dir)
    
    return results


if __name__ == "__main__":
    run_validation()