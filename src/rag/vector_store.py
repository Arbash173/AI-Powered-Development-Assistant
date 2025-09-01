"""
Vector store module for managing code embeddings in ChromaDB.
"""

from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from src.rag.embeddings import CodeEmbeddingManager
from src.utils.logger import get_logger
from src.config.settings import settings


class CodeVectorStore:
    """Vector store for managing code embeddings and similarity search."""
    
    def __init__(self):
        self.logger = get_logger("CodeVectorStore")
        self.embedding_manager = CodeEmbeddingManager()
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Create or get collections
        self.code_collection = self.client.get_or_create_collection(
            name="code_embeddings",
            metadata={"description": "Code embeddings for similarity search"}
        )
        
        self.documentation_collection = self.client.get_or_create_collection(
            name="documentation_embeddings",
            metadata={"description": "Documentation embeddings"}
        )
    
    async def add_code_file(
        self,
        file_path: str,
        code: str,
        language: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Add a code file to the vector store."""
        try:
            self.logger.info(f"Adding code file to vector store: {file_path}")
            
            # Generate embeddings for code chunks
            embeddings_data = await self.embedding_manager.embed_code_file(
                file_path=file_path,
                code=code,
                language=language
            )
            
            # Prepare data for ChromaDB
            ids = []
            embeddings = []
            documents = []
            metadatas = []
            
            for i, embedding_data in enumerate(embeddings_data):
                chunk_id = f"{file_path}_{i}"
                ids.append(chunk_id)
                embeddings.append(embedding_data["embedding"])
                documents.append(embedding_data["document"].page_content)
                
                # Combine metadata
                chunk_metadata = {
                    "file_path": file_path,
                    "language": language,
                    "chunk_type": embedding_data["document"].metadata.get("chunk_type", "unknown"),
                    "chunk_index": i,
                    **(metadata or {})
                }
                metadatas.append(chunk_metadata)
            
            # Add to ChromaDB
            self.code_collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            self.logger.info(f"Successfully added {len(embeddings_data)} chunks from {file_path}")
            return file_path
            
        except Exception as e:
            self.logger.error(f"Failed to add code file {file_path}: {e}")
            raise
    
    async def add_documentation(
        self,
        doc_id: str,
        content: str,
        doc_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Add documentation to the vector store."""
        try:
            self.logger.info(f"Adding documentation to vector store: {doc_id}")
            
            # Generate embedding
            embedding = await self.embedding_manager.embed_text(content)
            
            # Add to ChromaDB
            self.documentation_collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[{
                    "doc_type": doc_type,
                    **(metadata or {})
                }]
            )
            
            self.logger.info(f"Successfully added documentation: {doc_id}")
            return doc_id
            
        except Exception as e:
            self.logger.error(f"Failed to add documentation {doc_id}: {e}")
            raise
    
    async def search_similar_code(
        self,
        query: str,
        language: Optional[str] = None,
        chunk_type: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar code based on a query."""
        try:
            self.logger.info(f"Searching for similar code: {query}")
            
            # Generate query embedding
            query_embedding = await self.embedding_manager.embed_text(query)
            
            # Prepare where clause for filtering
            where_clause = {}
            if language:
                where_clause["language"] = language
            if chunk_type:
                where_clause["chunk_type"] = chunk_type
            
            # Search in ChromaDB
            results = self.code_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause if where_clause else None
            )
            
            # Process results
            similar_code = []
            for i in range(len(results["ids"][0])):
                similarity = results["distances"][0][i]
                
                # Filter by similarity threshold
                if similarity >= similarity_threshold:
                    similar_code.append({
                        "id": results["ids"][0][i],
                        "code": results["documents"][0][i],
                        "similarity": similarity,
                        "metadata": results["metadatas"][0][i]
                    })
            
            self.logger.info(f"Found {len(similar_code)} similar code chunks")
            return similar_code
            
        except Exception as e:
            self.logger.error(f"Failed to search similar code: {e}")
            raise
    
    async def search_similar_documentation(
        self,
        query: str,
        doc_type: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar documentation based on a query."""
        try:
            self.logger.info(f"Searching for similar documentation: {query}")
            
            # Generate query embedding
            query_embedding = await self.embedding_manager.embed_text(query)
            
            # Prepare where clause for filtering
            where_clause = {}
            if doc_type:
                where_clause["doc_type"] = doc_type
            
            # Search in ChromaDB
            results = self.documentation_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause if where_clause else None
            )
            
            # Process results
            similar_docs = []
            for i in range(len(results["ids"][0])):
                similarity = results["distances"][0][i]
                
                # Filter by similarity threshold
                if similarity >= similarity_threshold:
                    similar_docs.append({
                        "id": results["ids"][0][i],
                        "content": results["documents"][0][i],
                        "similarity": similarity,
                        "metadata": results["metadatas"][0][i]
                    })
            
            self.logger.info(f"Found {len(similar_docs)} similar documentation")
            return similar_docs
            
        except Exception as e:
            self.logger.error(f"Failed to search similar documentation: {e}")
            raise
    
    async def get_context_for_code_generation(
        self,
        requirements: str,
        language: str,
        top_k: int = 3
    ) -> Dict[str, Any]:
        """Get relevant context for code generation."""
        try:
            self.logger.info(f"Getting context for code generation in {language}")
            
            # Search for similar code patterns
            similar_code = await self.search_similar_code(
                query=requirements,
                language=language,
                top_k=top_k
            )
            
            # Search for relevant documentation
            similar_docs = await self.search_similar_documentation(
                query=requirements,
                top_k=top_k
            )
            
            # Combine context
            context = {
                "similar_code_patterns": similar_code,
                "relevant_documentation": similar_docs,
                "language": language,
                "requirements": requirements
            }
            
            self.logger.info(f"Generated context with {len(similar_code)} code patterns and {len(similar_docs)} docs")
            return context
            
        except Exception as e:
            self.logger.error(f"Failed to get context for code generation: {e}")
            raise
    
    def delete_file(self, file_path: str) -> bool:
        """Delete all embeddings for a specific file."""
        try:
            self.logger.info(f"Deleting embeddings for file: {file_path}")
            
            # Delete from code collection
            self.code_collection.delete(
                where={"file_path": file_path}
            )
            
            self.logger.info(f"Successfully deleted embeddings for {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete embeddings for {file_path}: {e}")
            return False
    
    def delete_documentation(self, doc_id: str) -> bool:
        """Delete documentation by ID."""
        try:
            self.logger.info(f"Deleting documentation: {doc_id}")
            
            # Delete from documentation collection
            self.documentation_collection.delete(
                ids=[doc_id]
            )
            
            self.logger.info(f"Successfully deleted documentation: {doc_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete documentation {doc_id}: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store collections."""
        try:
            code_count = self.code_collection.count()
            doc_count = self.documentation_collection.count()
            
            return {
                "code_embeddings": code_count,
                "documentation_embeddings": doc_count,
                "total_embeddings": code_count + doc_count
            }
        except Exception as e:
            self.logger.error(f"Failed to get collection stats: {e}")
            return {"error": str(e)}
    
    def reset_collections(self) -> bool:
        """Reset all collections (use with caution)."""
        try:
            self.logger.warning("Resetting all vector store collections")
            
            # Delete and recreate collections
            self.client.delete_collection("code_embeddings")
            self.client.delete_collection("documentation_embeddings")
            
            # Recreate collections
            self.code_collection = self.client.create_collection(
                name="code_embeddings",
                metadata={"description": "Code embeddings for similarity search"}
            )
            
            self.documentation_collection = self.client.create_collection(
                name="documentation_embeddings",
                metadata={"description": "Documentation embeddings"}
            )
            
            self.logger.info("Successfully reset all collections")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to reset collections: {e}")
            return False
