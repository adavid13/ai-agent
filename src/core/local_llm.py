import requests
from typing import List, Dict


class OllamaClient:
    """Client for local Ollama LLM."""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen3:235b"):
        self.base_url = base_url
        self.model = model
    
    def generate(self, prompt: str, system: str = None, temperature: float = 0.1) -> str:
        """Generate a response from the local LLM."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature
                }
            }
        )
        
        if response.status_code == 200:
            return response.json()["message"]["content"]
        else:
            raise Exception(f"Ollama error: {response.text}")
    
    def generate_json(self, prompt: str, system: str = None) -> dict:
        """Generate a JSON response."""
        import json
        
        # Add JSON instruction to prompt
        full_prompt = prompt + "\n\nRespond with valid JSON only, no other text."
        
        response = self.generate(full_prompt, system, temperature=0.0)
        
        # Try to extract JSON from response
        try:
            # Try direct parse
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to find JSON in response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            raise ValueError(f"Could not parse JSON from response: {response[:200]}")