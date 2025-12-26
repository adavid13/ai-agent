# debug_retrieval.py
from core.vector_store import VectorStore
from core.document_processor import DocumentProcessor

def debug_query(question: str, doc_path: str):
    """Debug what's being retrieved for a question."""
    
    # Process the document
    processor = DocumentProcessor()
    metadata, chunks = processor.process_document(doc_path)
    
    print(f"📄 Document: {metadata.filename}")
    print(f"📦 Total chunks: {len(chunks)}")
    print("-" * 60)
    
    # First, let's find which chunk ACTUALLY contains the answer
    print("\n🔍 Searching for 'startled' and 'Hastings' in chunks:")
    for i, chunk in enumerate(chunks):
        content_lower = chunk.content.lower()
        if 'startled' in content_lower or 'hastings' in content_lower:
            has_startled = '✓' if 'startled' in content_lower else '✗'
            has_hastings = '✓' if 'hastings' in content_lower else '✗'
            print(f"\n  Chunk {i}: startled={has_startled}, hastings={has_hastings}")
            print(f"  Content preview: {chunk.content[:200]}...")
    
    # Now let's see what the vector search returns
    print("\n" + "=" * 60)
    print(f"🔎 Vector search results for: '{question}'")
    print("=" * 60)
    
    store = VectorStore()
    store.add_chunks(chunks)
    
    # Get more results than usual to see ranking
    results = store.search(question, top_k=10)
    
    for i, ctx in enumerate(results):
        print(f"\n📍 Rank {i+1} | Score: {ctx.similarity_score:.4f}")
        print(f"   Chunk ID: {ctx.chunk_id}")
        
        # Check if this chunk has our keywords
        has_answer = 'startled' in ctx.content.lower() and 'hastings' in ctx.content.lower()
        if has_answer:
            print(f"   ✅ THIS CHUNK LIKELY HAS THE ANSWER!")
        
        print(f"   Preview: {ctx.content[:150]}...")
    
    # Key diagnostic
    print("\n" + "=" * 60)
    print("📊 DIAGNOSIS:")
    answer_chunk_rank = None
    for i, ctx in enumerate(results):
        if 'startled' in ctx.content.lower() and 'hastings' in ctx.content.lower():
            answer_chunk_rank = i + 1
            break
    
    if answer_chunk_rank is None:
        print("❌ The chunk with the answer was NOT in top 10 results!")
        print("   → The embedding model is failing to match the query to relevant content")
    elif answer_chunk_rank > 5:
        print(f"⚠️  The answer chunk is at rank {answer_chunk_rank} (outside default top_k=5)")
        print("   → Increase top_k or improve embeddings")
    else:
        print(f"✅ Answer chunk found at rank {answer_chunk_rank}")
        print("   → Retrieval is working, issue might be elsewhere")


if __name__ == "__main__":
    debug_query(
        question="Who startled Hastings?",
        doc_path="../docs/An.docx"
    )