"""
FastAPI endpoints for the AI-Powered Development Assistant.
"""

import time
import uuid
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import StreamingResponse
from src.api.models import (
    CodeRequest,
    CodeResponse,
    ReviewRequest,
    ReviewResponse,
    DocumentationRequest,
    DocumentationResponse,
    AgentRequest,
    AgentResponse,
    HealthResponse,
    ErrorResponse,
    FileUploadResponse,
    TaskType,
    Language
)
from src.chains.base_chain import (
    CodeGenerationChain,
    CodeReviewChain,
    DocumentationChain,
    BugDetectionChain
)
from src.agents.orchestrator import WorkflowManager
from src.rag.vector_store import CodeVectorStore
from src.utils.logger import get_logger
from src.config.settings import settings
from langchain_openai import ChatOpenAI


# Initialize components
logger = get_logger("API")
llm = ChatOpenAI(
    model=settings.openai_model,
    temperature=settings.openai_temperature,
    max_tokens=settings.openai_max_tokens,
    api_key=settings.openai_api_key
)

# Initialize chains
code_generation_chain = CodeGenerationChain(llm=llm)
code_review_chain = CodeReviewChain(llm=llm)
documentation_chain = DocumentationChain(llm=llm)
bug_detection_chain = BugDetectionChain(llm=llm)

# Initialize managers
workflow_manager = WorkflowManager()
vector_store = CodeVectorStore()

# Create router
router = APIRouter(prefix=settings.api_prefix)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    import time
    start_time = time.time()
    
    try:
        # Check components
        components = {
            "openai": "healthy",
            "vector_store": "healthy",
            "workflow_manager": "healthy"
        }
        
        # Test OpenAI connection
        try:
            response = llm.predict("test")
            components["openai"] = "healthy"
        except Exception as e:
            components["openai"] = f"error: {str(e)}"
        
        # Test vector store
        try:
            stats = vector_store.get_collection_stats()
            components["vector_store"] = "healthy"
        except Exception as e:
            components["vector_store"] = f"error: {str(e)}"
        
        return HealthResponse(
            status="healthy",
            version=settings.app_version,
            uptime=time.time() - start_time,
            components=components
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/code/generate", response_model=CodeResponse)
async def generate_code(request: CodeRequest):
    """Generate code based on requirements."""
    start_time = time.time()
    task_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Code generation request: {task_id}")
        
        # Validate request
        if not request.requirements and not request.code:
            raise HTTPException(
                status_code=400,
                detail="Either requirements or code must be provided"
            )
        
        # Get context from vector store if available
        context = request.context or ""
        if request.requirements:
            try:
                rag_context = await vector_store.get_context_for_code_generation(
                    requirements=request.requirements,
                    language=request.language.value
                )
                context += f"\n\nRelevant context:\n{rag_context}"
            except Exception as e:
                logger.warning(f"Failed to get RAG context: {e}")
        
        # Execute code generation
        result = code_generation_chain.run({
            "language": request.language.value,
            "requirements": request.requirements or "",
            "context": context
        })
        
        processing_time = time.time() - start_time
        
        return CodeResponse(
            task_id=task_id,
            status="completed",
            result=result,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Code generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/code/review", response_model=ReviewResponse)
async def review_code(request: ReviewRequest):
    """Review code and provide feedback."""
    start_time = time.time()
    task_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Code review request: {task_id}")
        
        # Execute code review
        result = code_review_chain.run({
            "language": request.language.value,
            "code": request.code,
            "review_criteria": ", ".join(request.review_criteria)
        })
        
        # Parse the result (assuming it's JSON)
        import json
        try:
            review_data = json.loads(result)
        except:
            # If not JSON, create a basic structure
            review_data = {
                "score": 75,
                "security_issues": [],
                "performance_issues": [],
                "style_issues": [],
                "suggestions": [result],
                "positive_aspects": []
            }
        
        processing_time = time.time() - start_time
        
        return ReviewResponse(
            task_id=task_id,
            overall_score=review_data.get("score", 75),
            issues=review_data.get("issues", []),
            suggestions=review_data.get("suggestions", []),
            security_issues=review_data.get("security_issues", []),
            performance_issues=review_data.get("performance_issues", []),
            style_issues=review_data.get("style_issues", [])
        )
        
    except Exception as e:
        logger.error(f"Code review failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/code/documentation", response_model=DocumentationResponse)
async def generate_documentation(request: DocumentationRequest):
    """Generate documentation for code."""
    start_time = time.time()
    task_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Documentation generation request: {task_id}")
        
        # Execute documentation generation
        result = documentation_chain.run({
            "language": request.language.value,
            "code": request.code,
            "doc_type": request.doc_type,
            "style": request.style or "google"
        })
        
        processing_time = time.time() - start_time
        
        return DocumentationResponse(
            task_id=task_id,
            documented_code=result,
            docstrings=[{"content": result}],
            readme_content=f"# Generated Documentation\n\n{result}",
            api_docs=result
        )
        
    except Exception as e:
        logger.error(f"Documentation generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/code/bug-detection", response_model=CodeResponse)
async def detect_bugs(request: CodeRequest):
    """Detect bugs and issues in code."""
    start_time = time.time()
    task_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Bug detection request: {task_id}")
        
        if not request.code:
            raise HTTPException(
                status_code=400,
                detail="Code must be provided for bug detection"
            )
        
        # Execute bug detection
        result = bug_detection_chain.run({
            "language": request.language.value,
            "code": request.code
        })
        
        processing_time = time.time() - start_time
        
        return CodeResponse(
            task_id=task_id,
            status="completed",
            result=result,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Bug detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/agents/execute", response_model=AgentResponse)
async def execute_multi_agent_workflow(request: AgentRequest):
    """Execute a multi-agent workflow."""
    start_time = time.time()
    task_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Multi-agent workflow request: {task_id}")
        
        # Create and execute workflow
        workflow_id = await workflow_manager.create_workflow(
            task_description=request.task_description,
            agents=request.agents,
            context=request.context
        )
        
        result = await workflow_manager.execute_workflow(workflow_id)
        
        processing_time = time.time() - start_time
        
        return AgentResponse(
            task_id=task_id,
            workflow_id=workflow_id,
            agent_results=result.get("agent_results", {}),
            final_result=result.get("final_result", ""),
            workflow_status=result.get("status", "completed")
        )
        
    except Exception as e:
        logger.error(f"Multi-agent workflow failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/agents/available")
async def get_available_agents():
    """Get list of available agents."""
    try:
        agents = workflow_manager.orchestrator.get_available_agents()
        return {"agents": agents}
    except Exception as e:
        logger.error(f"Failed to get available agents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/workflows")
async def list_workflows():
    """List all workflows."""
    try:
        workflows = workflow_manager.list_workflows()
        return {"workflows": workflows}
    except Exception as e:
        logger.error(f"Failed to list workflows: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/workflows/{workflow_id}")
async def get_workflow_status(workflow_id: str):
    """Get status of a specific workflow."""
    try:
        status = workflow_manager.get_workflow_status(workflow_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to get workflow status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/files/upload", response_model=FileUploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """Upload a code file to the vector store."""
    try:
        logger.info(f"File upload request: {file.filename}")
        
        # Validate file size
        if file.size > settings.max_file_size_mb * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size is {settings.max_file_size_mb}MB"
            )
        
        # Read file content
        content = await file.read()
        code = content.decode('utf-8')
        
        # Detect language from file extension
        language = _detect_language_from_filename(file.filename)
        
        # Generate file ID
        file_id = str(uuid.uuid4())
        
        # Add to vector store in background
        if background_tasks:
            background_tasks.add_task(
                _add_file_to_vector_store,
                file_id,
                file.filename,
                code,
                language
            )
        
        return FileUploadResponse(
            file_id=file_id,
            filename=file.filename,
            size=file.size,
            language=language
        )
        
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/rag/search")
async def search_similar_code(
    query: str,
    language: Language = None,
    chunk_type: str = None,
    top_k: int = 5
):
    """Search for similar code in the vector store."""
    try:
        logger.info(f"RAG search request: {query}")
        
        similar_code = await vector_store.search_similar_code(
            query=query,
            language=language.value if language else None,
            chunk_type=chunk_type,
            top_k=top_k
        )
        
        return {
            "query": query,
            "results": similar_code,
            "total_results": len(similar_code)
        }
        
    except Exception as e:
        logger.error(f"RAG search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/rag/stats")
async def get_vector_store_stats():
    """Get vector store statistics."""
    try:
        stats = vector_store.get_collection_stats()
        return stats
    except Exception as e:
        logger.error(f"Failed to get vector store stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/rag/files/{file_path:path}")
async def delete_file_from_vector_store(file_path: str):
    """Delete a file from the vector store."""
    try:
        success = vector_store.delete_file(file_path)
        if success:
            return {"message": f"File {file_path} deleted successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to delete file")
    except Exception as e:
        logger.error(f"Failed to delete file {file_path}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rag/reset")
async def reset_vector_store():
    """Reset the vector store (use with caution)."""
    try:
        success = vector_store.reset_collections()
        if success:
            return {"message": "Vector store reset successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to reset vector store")
    except Exception as e:
        logger.error(f"Failed to reset vector store: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Helper functions
def _detect_language_from_filename(filename: str) -> Language:
    """Detect programming language from file extension."""
    extension = filename.lower().split('.')[-1]
    
    language_map = {
        'py': Language.PYTHON,
        'js': Language.JAVASCRIPT,
        'ts': Language.TYPESCRIPT,
        'java': Language.JAVA,
        'cpp': Language.CPP,
        'cc': Language.CPP,
        'cxx': Language.CPP,
        'go': Language.GO,
        'rs': Language.RUST
    }
    
    return language_map.get(extension, Language.PYTHON)


async def _add_file_to_vector_store(
    file_id: str,
    filename: str,
    code: str,
    language: Language
):
    """Add a file to the vector store in the background."""
    try:
        await vector_store.add_code_file(
            file_path=filename,
            code=code,
            language=language.value,
            metadata={"file_id": file_id}
        )
        logger.info(f"Successfully added file {filename} to vector store")
    except Exception as e:
        logger.error(f"Failed to add file {filename} to vector store: {e}")
