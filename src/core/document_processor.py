"""
Document processing: loading and chunking Word documents.
"""

from docx import Document
from pathlib import Path
from typing import List, Generator, Tuple
import hashlib
import re

from models.schemas import TextChunk, DocumentMetadata


class DocumentProcessor:
    """Handles loading and chunking of Word documents."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_document(self, file_path: str) -> str:
        """Load text content from a Word document."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        if path.suffix.lower() != '.docx':
            raise ValueError(f"Expected .docx file, got: {path.suffix}")
        
        doc = Document(file_path)
        
        # Extract text from paragraphs
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    full_text.append(" | ".join(row_text))
        
        return "\n\n".join(full_text)
    
    def generate_doc_id(self, file_path: str, content: str) -> str:
        """Generate a unique document ID."""
        hash_input = f"{file_path}:{content[:1000]}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
    
    def chunk_text(
        self, 
        text: str, 
        doc_id: str,
        filename: str
    ) -> Generator[TextChunk, None, None]:
        """Split text into overlapping chunks."""
        # Clean the text
        text = re.sub(r'\s+', ' ', text).strip()
        
        if len(text) <= self.chunk_size:
            yield TextChunk(
                chunk_id=f"{doc_id}_0",
                doc_id=doc_id,
                content=text,
                metadata={"filename": filename, "chunk_index": 0},
                start_char=0,
                end_char=len(text)
            )
            return
        
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                for punct in ['. ', '! ', '? ', '\n']:
                    last_punct = text[start:end].rfind(punct)
                    if last_punct != -1 and last_punct > self.chunk_size // 2:
                        end = start + last_punct + 1
                        break
            
            chunk_content = text[start:end].strip()
            
            if chunk_content:
                yield TextChunk(
                    chunk_id=f"{doc_id}_{chunk_index}",
                    doc_id=doc_id,
                    content=chunk_content,
                    metadata={"filename": filename, "chunk_index": chunk_index},
                    start_char=start,
                    end_char=end
                )
                chunk_index += 1
            
            start = end - self.chunk_overlap
            if start >= len(text):
                break
    
    def process_document(self, file_path: str) -> Tuple[DocumentMetadata, List[TextChunk]]:
        """Process a document and return metadata and chunks."""
        filename = Path(file_path).name
        content = self.load_document(file_path)
        doc_id = self.generate_doc_id(file_path, content)
        
        chunks = list(self.chunk_text(content, doc_id, filename))
        
        metadata = DocumentMetadata(
            doc_id=doc_id,
            filename=filename,
            total_chunks=len(chunks)
        )
        
        return metadata, chunks
    
    def process_multiple_documents(
        self, 
        file_paths: List[str]
    ) -> Tuple[List[DocumentMetadata], List[TextChunk]]:
        """Process multiple documents."""
        all_metadata = []
        all_chunks = []
        
        for file_path in file_paths:
            try:
                metadata, chunks = self.process_document(file_path)
                all_metadata.append(metadata)
                all_chunks.extend(chunks)
                print(f"✓ Processed: {metadata.filename} ({metadata.total_chunks} chunks)")
            except Exception as e:
                print(f"✗ Error processing {file_path}: {e}")
        
        return all_metadata, all_chunks