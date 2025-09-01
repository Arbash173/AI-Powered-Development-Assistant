"""
Main FastAPI application for the AI-Powered Development Assistant.
"""

import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from src.api.endpoints import router
from src.config.settings import settings
from src.utils.logger import get_logger, setup_logging

# Setup logging
setup_logging()
logger = get_logger("Main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting AI-Powered Development Assistant...")
    logger.info(f"Environment: {'Development' if settings.debug else 'Production'}")
    logger.info(f"OpenAI Model: {settings.openai_model}")
    logger.info(f"Vector DB Type: {settings.vector_db_type}")
    
    # Startup tasks
    try:
        # Initialize components here if needed
        logger.info("Application startup completed successfully")
    except Exception as e:
        logger.error(f"Application startup failed: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down AI-Powered Development Assistant...")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
    AI-Powered Development Assistant
    
    A comprehensive coding assistant that leverages LangChain and LangGraph for agentic workflows,
    implements RAG pipelines for context-aware code suggestions, and features multi-agent architectures
    for automated code review and documentation generation.
    
    ## Features
    
    * **Code Generation**: Generate code based on requirements and context
    * **Code Review**: Automated code review with security, performance, and style analysis
    * **Documentation**: Generate comprehensive documentation for code
    * **Bug Detection**: Identify potential bugs and issues in code
    * **Multi-Agent Workflows**: Coordinate multiple AI agents for complex tasks
    * **RAG Pipeline**: Context-aware suggestions using vector embeddings
    * **File Management**: Upload and manage code files in the vector store
    
    ## Quick Start
    
    1. Check the health endpoint: `GET /api/v1/health`
    2. Generate code: `POST /api/v1/code/generate`
    3. Review code: `POST /api/v1/code/review`
    4. Upload files: `POST /api/v1/files/upload`
    """,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
    lifespan=lifespan
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else ["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"] if settings.debug else ["yourdomain.com"]
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add processing time header to responses."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests."""
    start_time = time.time()
    
    # Log request
    logger.info(
        f"Request: {request.method} {request.url.path}",
        method=request.method,
        path=request.url.path,
        client_ip=request.client.host if request.client else "unknown"
    )
    
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        
        # Log response
        logger.info(
            f"Response: {response.status_code}",
            status_code=response.status_code,
            process_time=process_time
        )
        
        return response
        
    except Exception as e:
        process_time = time.time() - start_time
        logger.error(
            f"Request failed: {str(e)}",
            method=request.method,
            path=request.url.path,
            process_time=process_time,
            error=str(e)
        )
        raise


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    logger.error(
        f"HTTP Exception: {exc.status_code} - {exc.detail}",
        status_code=exc.status_code,
        detail=exc.detail,
        path=request.url.path
    )
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "error_code": f"HTTP_{exc.status_code}",
            "path": request.url.path,
            "timestamp": time.time()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error(
        f"Unhandled Exception: {str(exc)}",
        error=str(exc),
        path=request.url.path,
        exc_info=True
    )
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "error_code": "INTERNAL_ERROR",
            "path": request.url.path,
            "timestamp": time.time()
        }
    )


# Include API routes
app.include_router(router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI-Powered Development Assistant",
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs" if settings.debug else None,
        "health": f"{settings.api_prefix}/health"
    }


@app.get("/ping")
async def ping():
    """Simple ping endpoint."""
    return {"message": "pong", "timestamp": time.time()}


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
