from typing import List, Dict
from dataclasses import dataclass

@dataclass
class TestCase:
    question: str
    expected_answer: str
    source_doc: str

class Evaluator:
    """Offline evaluation against ground-truth test sets."""
    
    def __init__(self, agent):
        self.agent = agent
    
    def load_test_set(self, path: str) -> List[TestCase]:
        """Load test cases from JSON file."""
        import json
        with open(path) as f:
            data = json.load(f)
        return [TestCase(**tc) for tc in data]
    
    def evaluate(self, test_cases: List[TestCase]) -> Dict:
        """Run evaluation and compute metrics."""
        results = []
        
        for tc in test_cases:
            response = self.agent.ask(tc.question)
            
            # Compute overlap metrics
            f1 = self._compute_f1(response.answer, tc.expected_answer)
            exact_match = response.answer.strip() == tc.expected_answer.strip()
            
            results.append({
                "question": tc.question,
                "expected": tc.expected_answer,
                "actual": response.answer,
                "f1_score": f1,
                "exact_match": exact_match,
                "faithfulness_score": response.faithfulness.overall_score
            })
        
        return {
            "num_cases": len(results),
            "avg_f1": sum(r["f1_score"] for r in results) / len(results),
            "exact_match_rate": sum(r["exact_match"] for r in results) / len(results),
            "avg_faithfulness": sum(r["faithfulness_score"] for r in results) / len(results),
            "details": results
        }
    
    def _compute_f1(self, predicted: str, expected: str) -> float:
        """Token-level F1 score."""
        pred_tokens = set(predicted.lower().split())
        exp_tokens = set(expected.lower().split())
        
        if not pred_tokens or not exp_tokens:
            return 0.0
        
        overlap = pred_tokens & exp_tokens
        precision = len(overlap) / len(pred_tokens)
        recall = len(overlap) / len(exp_tokens)
        
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)