#!/usr/bin/env python3
"""
Document QA Agent - Main entry point.

Usage:
    # Cloud (OpenAI)
    python main.py --cloud --docs ./documents/
    
    # Local (llama-cpp-python)
    python main.py --local --docs ./documents/
    
    # Local with GPU
    python main.py --local --gpu-layers 35 --docs ./documents/
    
    # Server mode
    python main.py --mode server --cloud --port 8000
"""

import uvicorn
from pathlib import Path
import argparse
import glob

from config import config, set_backend


def get_docx_files(input_path: str) -> list:
    """Get list of .docx files from input path."""
    input_path = input_path.strip()
    path = Path(input_path)
    
    if path.is_dir():
        files = list(path.glob("*.docx"))
        print(f"📁 Found {len(files)} .docx files in: {input_path}")
        return [str(f) for f in sorted(files)]
    
    if "*" in input_path:
        files = glob.glob(input_path)
        files = [f for f in files if f.endswith('.docx')]
        print(f"📁 Found {len(files)} .docx files matching: {input_path}")
        return sorted(files)
    
    if "," in input_path:
        return [p.strip() for p in input_path.split(",") if p.strip()]
    
    if path.exists() and path.suffix.lower() == '.docx':
        return [input_path]
    
    print(f"⚠️ Invalid path: {input_path}")
    return []


def debug_search(agent, question: str):
    """Debug search results for a question."""
    print(f"\n🔍 DEBUG: '{question}'")
    print("=" * 60)
    
    # Get keywords from user
    print("\nEnter keywords expected in answer chunk (comma-separated, or Enter to skip):")
    keywords_input = input("> ").strip()
    keywords = [k.strip().lower() for k in keywords_input.split(",") if k.strip()] if keywords_input else []
    
    if keywords:
        print(f"Looking for keywords: {keywords}")
    
    # Get search results
    results = agent.vector_store.search(question, top_k=20)
    total_chunks = agent.vector_store.collection.count()
    
    print(f"\nTotal chunks in store: {total_chunks}")
    print(f"\nTop 20 results:")
    print("-" * 70)
    
    answer_found_at = None
    
    for i, ctx in enumerate(results):
        content_lower = ctx.content.lower()
        
        # Check keyword matches
        matches = [k for k in keywords if k in content_lower] if keywords else []
        all_found = len(matches) == len(keywords) and len(keywords) > 0
        
        # Build marker
        if all_found:
            marker = "✅ ALL KEYWORDS FOUND"
            if answer_found_at is None:
                answer_found_at = i + 1
        elif matches:
            marker = f"📍 has: {', '.join(matches)}"
        else:
            marker = ""
        
        # Truncate filename for display
        filename = ctx.source_filename[:22].ljust(22)
        
        # Always show score and filename
        print(f"Rank {i+1:2d} | Score: {ctx.similarity_score:.4f} | {filename} | {marker}")
        
        # Show preview for top 5 OR if there are matches
        if i < 5 or matches:
            # Create a meaningful preview
            preview = ctx.content[:100].replace('\n', ' ').strip()
            print(f"         └─ {preview}...")
    
    print("-" * 70)
    
    # Summary
    if keywords:
        if answer_found_at:
            print(f"\n📊 Chunk with all keywords found at rank {answer_found_at}")
            if answer_found_at > config.top_k:
                print(f"   ⚠️ Outside top_k={config.top_k}! Increase top_k to {answer_found_at + 2}")
            else:
                print(f"   ✅ Within top_k - should be retrievable")
        else:
            print(f"\n❌ No chunk contains ALL keywords in top 20")
            print("   Searching entire corpus...")
            search_all_chunks_for_keywords(agent, keywords)
    else:
        print(f"\n💡 Tip: Enter keywords to find specific chunks")
        print(f"   Example keywords for this question might be names, key terms, or quoted phrases")
    
    # Show what query rewrites would be used
    print(f"\n📝 Query rewrites that would be used:")
    try:
        rewrites = agent.query_rewriter.rewrite(question)
        for r in rewrites:
            print(f"   • {r}")
    except Exception as e:
        print(f"   (Could not generate rewrites: {e})")


def search_all_chunks_for_keywords(agent, keywords: list[str]):
    """Search all chunks for keywords."""
    all_data = agent.vector_store.collection.get(include=["documents", "metadatas"])
    
    matching = []
    partial = []
    
    for i, (content, meta) in enumerate(zip(all_data['documents'], all_data['metadatas'])):
        content_lower = content.lower()
        matches = [k for k in keywords if k in content_lower]
        
        if len(matches) == len(keywords):
            matching.append({
                'index': i,
                'filename': meta.get('filename', 'unknown'),
                'preview': content[:150]
            })
        elif matches:
            partial.append({
                'filename': meta.get('filename', 'unknown'),
                'matches': matches
            })
    
    if matching:
        print(f"\n✅ Found {len(matching)} chunk(s) with ALL keywords:")
        for m in matching[:5]:
            print(f"   📄 {m['filename']}")
            print(f"      {m['preview'][:100]}...")
        if len(matching) > 5:
            print(f"   ... and {len(matching) - 5} more")
        print("\n💡 These chunks exist but weren't retrieved. Possible issues:")
        print("   1. Semantic gap between question and content")
        print("   2. Try rephrasing your question")
        print("   3. Use quotes for exact phrases: \"exact phrase\"")
    else:
        print(f"\n❌ No chunks contain all keywords: {keywords}")
        if partial:
            print(f"\n📍 Partial matches (some keywords found):")
            for p in partial[:10]:
                print(f"   {p['filename']}: has {p['matches']}")


def interactive_chunk_browser(agent):
    """Browse chunks interactively."""
    print("\n📚 CHUNK BROWSER (type 'quit' to exit)")
    print("Commands: search <text>, show <n>, stats, quit")
    
    all_data = agent.vector_store.collection.get(include=["documents", "metadatas"])
    
    while True:
        cmd = input("\nBrowser> ").strip()
        
        if cmd.lower() == 'quit':
            break
        elif cmd.lower() == 'stats':
            files = {}
            for meta in all_data['metadatas']:
                fname = meta.get('filename', 'unknown')
                files[fname] = files.get(fname, 0) + 1
            print(f"Total chunks: {len(all_data['ids'])}, Files: {len(files)}")
            for fname, count in sorted(files.items()):
                print(f"  {fname}: {count}")
        elif cmd.lower().startswith('search '):
            text = cmd[7:].lower()
            for i, (content, meta) in enumerate(zip(all_data['documents'], all_data['metadatas'])):
                if text in content.lower():
                    pos = content.lower().find(text)
                    snippet = content[max(0,pos-30):pos+len(text)+30].replace('\n', ' ')
                    print(f"  [{i}] {meta.get('filename','?')}: ...{snippet}...")
        elif cmd.lower().startswith('show '):
            try:
                idx = int(cmd[5:])
                print(f"\n--- Chunk {idx} ---")
                print(f"File: {all_data['metadatas'][idx].get('filename')}")
                print(all_data['documents'][idx])
            except (ValueError, IndexError):
                print("Invalid index")


def run_interactive(docs_path: str = None):
    """Run agent in interactive mode."""
    from agent.qa_agent import DocumentQAAgent
    
    agent = DocumentQAAgent()
    
    print("=" * 60)
    print("Document QA Agent - Interactive Mode")
    print("=" * 60)
    
    # Load documents
    if docs_path:
        doc_input = docs_path
        print(f"\n📂 Using: {docs_path}")
    else:
        print("\nEnter path to Word documents (directory, pattern, or file):")
        doc_input = input("> ").strip()
    
    if doc_input:
        doc_paths = get_docx_files(doc_input)
        if doc_paths:
            agent.ingest_documents(doc_paths)
        else:
            print("❌ No valid .docx files found!")
            return
    else:
        print("❌ No documents provided!")
        return
    
    print("\nCommands: debug <q>, search <text>, browse, status, validate, quit")
    print("-" * 60)
    
    while True:
        user_input = input("\nQuestion: ").strip()
        
        if not user_input:
            continue
        elif user_input.lower() == 'quit':
            break
        elif user_input.lower() == 'status':
            status = agent.get_status()
            print(f"LLM: {status['llm_description']}")
            print(f"Documents: {status['ingested_documents']}, Chunks: {status['total_chunks']}")
        elif user_input.lower() == 'browse':
            interactive_chunk_browser(agent)
        elif user_input.lower().startswith('search '):
            text = user_input[7:].lower()
            all_data = agent.vector_store.collection.get(include=["documents", "metadatas"])
            count = 0
            for content, meta in zip(all_data['documents'], all_data['metadatas']):
                if text in content.lower():
                    pos = content.lower().find(text)
                    snippet = content[max(0,pos-40):pos+len(text)+40].replace('\n', ' ')
                    print(f"  📍 {meta.get('filename','?')}: ...{snippet}...")
                    count += 1
                    if count >= 10:
                        print("  ...")
                        break
        elif user_input.lower().startswith('debug '):
            debug_search(agent, user_input[6:].strip())
        elif user_input.lower() == 'validate':
            try:
                from tests.test_faithfulness import run_validation
                run_validation()
            except Exception as e:
                print(f"❌ Validation failed: {e}")
        elif user_input.lower().startswith('add '):
            new_files = get_docx_files(user_input[4:].strip())
            if new_files:
                agent.ingest_documents(new_files)
        else:
            # Regular question
            response = agent.ask(user_input)
            
            print(f"\n📝 Answer:\n{response.answer}")
            print(f"\n📊 Faithfulness: {response.faithfulness.overall_score:.2f}")
            print(f"   Citation: {response.faithfulness.citation_coverage:.2f}")
            print(f"   NLI: {response.faithfulness.nli_entailment_score:.2f}")
            print(f"   Claims: {response.faithfulness.claim_support_ratio:.2f}")
            print(f"   Confidence: {response.faithfulness.confidence_score:.2f}")
            
            if response.faithfulness.warnings:
                print(f"\n⚠️ Warnings: {response.faithfulness.warnings}")
            
            print(f"\n⏱️ Time: {response.processing_time_ms:.0f}ms")


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run as API server."""
    from service.api import app
    print(f"Starting server on {host}:{port}")
    print(f"LLM: {config.llm_description}")
    uvicorn.run(app, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(
        description="Document QA Agent with Faithfulness Monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Cloud (OpenAI)
  python main.py --cloud --docs ./documents/
  
  # Local (CPU)
  python main.py --local --docs ./documents/
  
  # Local with GPU (35 layers on GPU)
  python main.py --local --gpu-layers 35 --docs ./documents/
  
  # Server mode
  python main.py --mode server --cloud --port 8000

Installation for local GPU:
  CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python --force-reinstall
  # Or use pre-built wheels:
  pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
        """
    )
    
    parser.add_argument("--mode", choices=["interactive", "server"], default="interactive")
    parser.add_argument("--docs", type=str, default=None, help="Path to documents")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    
    # LLM backend
    backend_group = parser.add_mutually_exclusive_group()
    backend_group.add_argument("--cloud", action="store_true", help="Use OpenAI (cloud)")
    backend_group.add_argument("--local", action="store_true", help="Use llama-cpp (local)")
    
    # Model options
    parser.add_argument("--model", type=str, default=None, help="Model name/file")
    parser.add_argument("--gpu-layers", type=int, default=0, 
                       help="GPU layers for local LLM (0=CPU, -1=all, or specific number)")
    
    args = parser.parse_args()
    
    # Set backend
    if args.local:
        backend = "local"
    elif args.cloud:
        backend = "openai"
    else:
        backend = config.llm_backend
    
    set_backend(backend, args.model, args.gpu_layers)
    
    if args.mode == "interactive":
        run_interactive(docs_path=args.docs)
    else:
        run_server(args.host, args.port)


if __name__ == "__main__":
    main()