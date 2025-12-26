# client/agent_client.py
"""
Example client for other agents to use the Document QA Service.
"""
import requests
from typing import Optional, Dict, Any


class DocumentQAClient:
    """Client for consuming the Document QA Agent Service."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
    
    def health_check(self) -> bool:
        """Check if the service is healthy."""
        try:
            response = requests.get(f"{self.base_url}/health")
            return response.status_code == 200
        except:
            return False
    
    def ingest_documents(self, file_paths: list) -> Dict[str, Any]:
        """Ingest documents into the service."""
        response = requests.post(
            f"{self.base_url}/ingest",
            json={"file_paths": file_paths}
        )
        response.raise_for_status()
        return response.json()
    
    def query(
        self, 
        question: str,
        top_k: Optional[int] = None,
        require_high_confidence: bool = False
    ) -> Dict[str, Any]:
        """
        Query the document store.
        
        Returns full response with faithfulness metrics.
        """
        payload = {
            "question": question,
            "require_high_confidence": require_high_confidence
        }
        if top_k:
            payload["top_k"] = top_k
        
        response = requests.post(
            f"{self.base_url}/query",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def query_simple(self, question: str) -> Dict[str, Any]:
        """Simple query returning just answer and confidence."""
        response = requests.post(
            f"{self.base_url}/query/simple",
            params={"question": question}
        )
        response.raise_for_status()
        return response.json()
    
    def get_status(self) -> Dict[str, Any]:
        """Get service status."""
        response = requests.get(f"{self.base_url}/status")
        response.raise_for_status()
        return response.json()


# Example usage by another agent
if __name__ == "__main__":
    client = DocumentQAClient()
    
    # Check health
    if not client.health_check():
        print("Service is not available!")
        exit(1)
    
    # Query with faithfulness check
    result = client.query(
        "What are the key findings in the report?",
        require_high_confidence=True
    )
    
    print(f"Answer: {result['answer']}")
    print(f"Faithfulness Score: {result['faithfulness']['overall_score']}")
    
    # Only trust high-confidence answers
    if result['faithfulness']['overall_score'] >= 0.7:
        print("✓ Answer is reliable")
    else:
        print("⚠ Answer may contain hallucinations")
        print(f"Warnings: {result['faithfulness']['warnings']}")