# monitoring/metrics.py
from dataclasses import dataclass, field
from typing import List, Dict
from datetime import datetime
import json


@dataclass
class QueryMetric:
    """Metrics for a single query."""
    timestamp: datetime
    question: str
    faithfulness_score: float
    citation_coverage: float
    nli_score: float
    claim_support_ratio: float
    confidence_score: float
    abstained: bool
    processing_time_ms: float
    num_sources: int
    warnings: List[str]


class MetricsCollector:
    """Collects and aggregates faithfulness metrics."""
    
    def __init__(self, max_history: int = 1000):
        self.metrics: List[QueryMetric] = []
        self.max_history = max_history
    
    def record(self, response) -> None:
        """Record metrics from an AnswerResponse."""
        metric = QueryMetric(
            timestamp=datetime.now(),
            question=response.question,
            faithfulness_score=response.faithfulness.overall_score,
            citation_coverage=response.faithfulness.citation_coverage,
            nli_score=response.faithfulness.nli_entailment_score,
            claim_support_ratio=response.faithfulness.claim_support_ratio,
            confidence_score=response.faithfulness.confidence_score,
            abstained=response.abstained,
            processing_time_ms=response.processing_time_ms,
            num_sources=len(response.sources),
            warnings=response.faithfulness.warnings
        )
        
        self.metrics.append(metric)
        
        # Trim history if needed
        if len(self.metrics) > self.max_history:
            self.metrics = self.metrics[-self.max_history:]
    
    def get_summary(self) -> Dict:
        """Get summary statistics."""
        if not self.metrics:
            return {"error": "No metrics recorded yet"}
        
        scores = [m.faithfulness_score for m in self.metrics]
        abstentions = sum(1 for m in self.metrics if m.abstained)
        low_confidence = sum(1 for m in self.metrics if m.faithfulness_score < 0.7)
        
        return {
            "total_queries": len(self.metrics),
            "avg_faithfulness_score": sum(scores) / len(scores),
            "min_faithfulness_score": min(scores),
            "max_faithfulness_score": max(scores),
            "abstention_rate": abstentions / len(self.metrics),
            "low_confidence_rate": low_confidence / len(self.metrics),
            "avg_processing_time_ms": sum(m.processing_time_ms for m in self.metrics) / len(self.metrics),
            "recent_warnings": [
                w for m in self.metrics[-10:] for w in m.warnings
            ]
        }
    
    def get_alerts(self, threshold: float = 0.6) -> List[Dict]:
        """Get alerts for low-faithfulness queries."""
        alerts = []
        for m in self.metrics:
            if m.faithfulness_score < threshold:
                alerts.append({
                    "timestamp": m.timestamp.isoformat(),
                    "question": m.question[:100],
                    "faithfulness_score": m.faithfulness_score,
                    "warnings": m.warnings
                })
        return alerts