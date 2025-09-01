"""
Embeddings module for the RAG pipeline.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from src.utils.logger import get_logger
from src.config.settings import settings


class EmbeddingManager:
    """Manager for handling embeddings in the RAG pipeline."""
    
    def __init__(self):
        self.logger = get_logger("EmbeddingManager")
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-ada-002",
            openai_api_key=settings.openai_api_key
        )
    
    async def embed_text(self, text: str) -> List[float]:
        """Embed a single text string."""
        try:
            embedding = await self.embeddings.aembed_query(text)
            return embedding
        except Exception as e:
            self.logger.error(f"Failed to embed text: {e}")
            raise
    
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple text strings."""
        try:
            embeddings = await self.embeddings.aembed_documents(texts)
            return embeddings
        except Exception as e:
            self.logger.error(f"Failed to embed texts: {e}")
            raise
    
    async def embed_documents(self, documents: List[Document]) -> List[List[float]]:
        """Embed a list of documents."""
        try:
            texts = [doc.page_content for doc in documents]
            return await self.embed_texts(texts)
        except Exception as e:
            self.logger.error(f"Failed to embed documents: {e}")
            raise
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings."""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Calculate cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            self.logger.error(f"Failed to calculate similarity: {e}")
            return 0.0
    
    def find_most_similar(
        self,
        query_embedding: List[float],
        candidate_embeddings: List[List[float]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Find the most similar embeddings to a query embedding."""
        try:
            similarities = []
            for i, candidate in enumerate(candidate_embeddings):
                similarity = self.calculate_similarity(query_embedding, candidate)
                similarities.append({
                    "index": i,
                    "similarity": similarity,
                    "embedding": candidate
                })
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x["similarity"], reverse=True)
            
            # Return top_k results
            return similarities[:top_k]
        except Exception as e:
            self.logger.error(f"Failed to find most similar embeddings: {e}")
            return []


class CodeEmbeddingManager(EmbeddingManager):
    """Specialized embedding manager for code documents."""
    
    def __init__(self):
        super().__init__()
        self.code_embeddings_cache: Dict[str, List[float]] = {}
    
    async def embed_code_chunk(
        self,
        code: str,
        language: str,
        chunk_type: str = "function",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Embed a code chunk with metadata."""
        try:
            # Create a structured representation for embedding
            structured_code = self._structure_code_for_embedding(code, language, chunk_type)
            
            # Generate embedding
            embedding = await self.embed_text(structured_code)
            
            # Create document
            document = Document(
                page_content=code,
                metadata={
                    "language": language,
                    "chunk_type": chunk_type,
                    "structured_content": structured_code,
                    **(metadata or {})
                }
            )
            
            return {
                "embedding": embedding,
                "document": document,
                "structured_content": structured_code
            }
        except Exception as e:
            self.logger.error(f"Failed to embed code chunk: {e}")
            raise
    
    def _structure_code_for_embedding(
        self,
        code: str,
        language: str,
        chunk_type: str
    ) -> str:
        """Structure code for better embedding representation."""
        return f"""
Language: {language}
Type: {chunk_type}
Code:
{code}
"""
    
    async def embed_code_file(
        self,
        file_path: str,
        code: str,
        language: str
    ) -> List[Dict[str, Any]]:
        """Embed an entire code file by chunking it."""
        try:
            chunks = self._chunk_code_file(code, language)
            embeddings = []
            
            for i, chunk in enumerate(chunks):
                embedding_result = await self.embed_code_chunk(
                    code=chunk["code"],
                    language=language,
                    chunk_type=chunk["type"],
                    metadata={
                        "file_path": file_path,
                        "chunk_index": i,
                        "line_start": chunk.get("line_start"),
                        "line_end": chunk.get("line_end")
                    }
                )
                embeddings.append(embedding_result)
            
            return embeddings
        except Exception as e:
            self.logger.error(f"Failed to embed code file: {e}")
            raise
    
    def _chunk_code_file(self, code: str, language: str) -> List[Dict[str, Any]]:
        """Chunk a code file into smaller pieces for embedding."""
        lines = code.split('\n')
        chunks = []
        
        if language.lower() == "python":
            chunks = self._chunk_python_code(lines)
        elif language.lower() in ["javascript", "typescript"]:
            chunks = self._chunk_js_code(lines)
        else:
            # Default chunking strategy
            chunks = self._chunk_generic_code(lines)
        
        return chunks
    
    def _chunk_python_code(self, lines: List[str]) -> List[Dict[str, Any]]:
        """Chunk Python code by functions, classes, and modules."""
        chunks = []
        current_chunk = []
        current_type = "module"
        line_start = 0
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # Detect function definitions
            if stripped.startswith("def ") and "(" in stripped:
                if current_chunk:
                    chunks.append({
                        "code": "\n".join(current_chunk),
                        "type": current_type,
                        "line_start": line_start,
                        "line_end": i - 1
                    })
                current_chunk = [line]
                current_type = "function"
                line_start = i
            
            # Detect class definitions
            elif stripped.startswith("class ") and ":" in stripped:
                if current_chunk:
                    chunks.append({
                        "code": "\n".join(current_chunk),
                        "type": current_type,
                        "line_start": line_start,
                        "line_end": i - 1
                    })
                current_chunk = [line]
                current_type = "class"
                line_start = i
            
            # Detect imports
            elif stripped.startswith(("import ", "from ")):
                if current_chunk and current_type != "imports":
                    chunks.append({
                        "code": "\n".join(current_chunk),
                        "type": current_type,
                        "line_start": line_start,
                        "line_end": i - 1
                    })
                if current_type != "imports":
                    current_chunk = [line]
                    current_type = "imports"
                    line_start = i
                else:
                    current_chunk.append(line)
            
            else:
                current_chunk.append(line)
        
        # Add the last chunk
        if current_chunk:
            chunks.append({
                "code": "\n".join(current_chunk),
                "type": current_type,
                "line_start": line_start,
                "line_end": len(lines) - 1
            })
        
        return chunks
    
    def _chunk_js_code(self, lines: List[str]) -> List[Dict[str, Any]]:
        """Chunk JavaScript/TypeScript code by functions and classes."""
        chunks = []
        current_chunk = []
        current_type = "module"
        line_start = 0
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # Detect function definitions
            if (stripped.startswith("function ") or 
                "function(" in stripped or 
                "=>" in stripped):
                if current_chunk:
                    chunks.append({
                        "code": "\n".join(current_chunk),
                        "type": current_type,
                        "line_start": line_start,
                        "line_end": i - 1
                    })
                current_chunk = [line]
                current_type = "function"
                line_start = i
            
            # Detect class definitions
            elif stripped.startswith("class "):
                if current_chunk:
                    chunks.append({
                        "code": "\n".join(current_chunk),
                        "type": current_type,
                        "line_start": line_start,
                        "line_end": i - 1
                    })
                current_chunk = [line]
                current_type = "class"
                line_start = i
            
            # Detect imports
            elif stripped.startswith(("import ", "export ")):
                if current_chunk and current_type != "imports":
                    chunks.append({
                        "code": "\n".join(current_chunk),
                        "type": current_type,
                        "line_start": line_start,
                        "line_end": i - 1
                    })
                if current_type != "imports":
                    current_chunk = [line]
                    current_type = "imports"
                    line_start = i
                else:
                    current_chunk.append(line)
            
            else:
                current_chunk.append(line)
        
        # Add the last chunk
        if current_chunk:
            chunks.append({
                "code": "\n".join(current_chunk),
                "type": current_type,
                "line_start": line_start,
                "line_end": len(lines) - 1
            })
        
        return chunks
    
    def _chunk_generic_code(self, lines: List[str]) -> List[Dict[str, Any]]:
        """Generic chunking strategy for other languages."""
        # Simple line-based chunking
        chunk_size = 50
        chunks = []
        
        for i in range(0, len(lines), chunk_size):
            chunk_lines = lines[i:i + chunk_size]
            chunks.append({
                "code": "\n".join(chunk_lines),
                "type": "code_block",
                "line_start": i,
                "line_end": min(i + chunk_size - 1, len(lines) - 1)
            })
        
        return chunks
