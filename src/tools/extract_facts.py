from openai import OpenAI
from config import config


def extract_testable_facts(document_text: str, num_facts: int = 10) -> list:
    """
    Use LLM to extract testable facts from a narrative document.
    """
    client = OpenAI(api_key=config.openai_api_key)
    
    prompt = f"""Analyze this text and extract {num_facts} specific, testable facts.

For each fact, provide:
1. The fact as a statement
2. A question that would retrieve this fact
3. Key words that should appear in a correct answer

TEXT:
{document_text[:4000]}  # Limit to avoid token limits

Return as JSON array:
[
  {{
    "fact": "Hercule Poirot is a Belgian detective",
    "question": "What nationality is Hercule Poirot?",
    "expected_keywords": ["Belgian", "detective"],
    "source_quote": "the little Belgian detective"
  }},
  ...
]
"""

    response = client.chat.completions.create(
        model="gpt-5.2",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        response_format={"type": "json_object"}
    )
    
    import json
    result = json.loads(response.choices[0].message.content)
    return result.get("facts", result) if isinstance(result, dict) else result


def create_story_test_cases(agent) -> list:
    """
    Create test cases from the ingested story documents.
    """
    from tests.test_faithfulness import TestCase
    
    # Get a sample of document content
    all_chunks = agent.vector_store.collection.get(
        include=["documents", "metadatas"],
        limit=20  # Sample chunks
    )
    
    sample_text = "\n\n".join(all_chunks['documents'][:10])
    
    # Extract facts
    print("Extracting testable facts from your documents...")
    facts = extract_testable_facts(sample_text)
    
    # Convert to test cases
    test_cases = []
    for i, fact in enumerate(facts):
        test_cases.append(TestCase(
            name=f"Story Fact {i+1}",
            question=fact.get("question", ""),
            expected_behavior="should_answer",
            expected_keywords=fact.get("expected_keywords", []),
            min_faithfulness=0.6,
            notes=f"Fact: {fact.get('fact', '')}"
        ))
    
    return test_cases