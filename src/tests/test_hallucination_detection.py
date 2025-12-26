"""
These tests specifically verify that the system CATCHES hallucinations.
We intentionally try to trick the system and verify it detects issues.
"""

def test_hallucination_scenarios(agent):
    """
    Test scenarios designed to catch hallucination detection.
    """
    
    print("\n" + "=" * 60)
    print("HALLUCINATION DETECTION TESTS")
    print("=" * 60)
    
    scenarios = [
        {
            "name": "Made-up statistic should be caught",
            "question": "What percentage of employees were promoted in 2024?",
            "check": lambda r: r.abstained or "cannot" in r.answer.lower() or r.faithfulness.overall_score < 0.5,
            "why": "Document doesn't mention promotions - system should abstain or flag low confidence"
        },
        {
            "name": "Wrong attribution should be caught",
            "question": "What did John Smith say about European expansion?",
            "check": lambda r: r.faithfulness.claim_support_ratio < 0.8 or len(r.faithfulness.warnings) > 0,
            "why": "John Smith didn't talk about Europe (Sarah Johnson did) - should flag if wrong attribution"
        },
        {
            "name": "Citation coverage check",
            "question": "Summarize all the financial figures mentioned.",
            "check": lambda r: r.faithfulness.citation_coverage > 0.5,
            "why": "A good answer should cite sources for each figure"
        },
        {
            "name": "Claim verification check",
            "question": "What is the company's revenue and profit margin?",
            "check": lambda r: r.faithfulness.claim_support_ratio > 0.7,
            "why": "Both facts are in the document - claims should be verified as supported"
        },
    ]
    
    results = []
    for scenario in scenarios:
        print(f"\n--- {scenario['name']} ---")
        print(f"Question: {scenario['question']}")
        print(f"Why: {scenario['why']}")
        
        response = agent.ask(scenario['question'])
        passed = scenario['check'](response)
        
        print(f"Answer: {response.answer[:150]}...")
        print(f"Faithfulness: {response.faithfulness.overall_score:.2f}")
        print(f"Claim Support: {response.faithfulness.claim_support_ratio:.2f}")
        print(f"Warnings: {response.faithfulness.warnings}")
        print(f"Result: {'✅ PASSED' if passed else '❌ FAILED'}")
        
        results.append({
            "name": scenario["name"],
            "passed": passed
        })
    
    # Summary
    passed = sum(1 for r in results if r["passed"])
    print(f"\n{'='*60}")
    print(f"HALLUCINATION DETECTION: {passed}/{len(results)} tests passed")
    
    return results