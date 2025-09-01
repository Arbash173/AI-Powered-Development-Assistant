"""
Pydantic models for API request/response validation.
"""

from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, validator


class TaskType(str, Enum):
    """Types of tasks that can be performed."""
    CODE_GENERATION = "code_generation"
    CODE_REVIEW = "code_review"
    DOCUMENTATION = "documentation"
    BUG_DETECTION = "bug_detection"
    REFACTORING = "refactoring"
    CODE_ANALYSIS = "code_analysis"


class Language(str, Enum):
    """Supported programming languages."""
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    CPP = "cpp"
    GO = "go"
    RUST = "rust"


class CodeRequest(BaseModel):
    """Request model for code-related operations."""
    task_type: TaskType = Field(..., description="Type of task to perform")
    language: Language = Field(..., description="Programming language")
    code: Optional[str] = Field(None, description="Source code to analyze/generate")
    requirements: Optional[str] = Field(None, description="Requirements or description")
    context: Optional[str] = Field(None, description="Additional context")
    file_path: Optional[str] = Field(None, description="File path for context")
    
    @validator("code", "requirements")
    def validate_content(cls, v):
        """Validate that at least one of code or requirements is provided."""
        if v is None or v.strip() == "":
            return v
        if len(v) > 100000:  # 100KB limit
            raise ValueError("Content too large. Maximum 100KB allowed.")
        return v


class CodeResponse(BaseModel):
    """Response model for code-related operations."""
    task_id: str = Field(..., description="Unique task identifier")
    status: str = Field(..., description="Task status")
    result: Optional[str] = Field(None, description="Generated or analyzed code")
    suggestions: Optional[List[str]] = Field(None, description="Code suggestions")
    issues: Optional[List[Dict[str, Any]]] = Field(None, description="Issues found")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")


class ReviewRequest(BaseModel):
    """Request model for code review operations."""
    code: str = Field(..., description="Source code to review")
    language: Language = Field(..., description="Programming language")
    review_criteria: Optional[List[str]] = Field(
        default=["security", "performance", "style", "best_practices"],
        description="Review criteria to apply"
    )
    context: Optional[str] = Field(None, description="Additional context")


class ReviewResponse(BaseModel):
    """Response model for code review operations."""
    task_id: str = Field(..., description="Unique task identifier")
    overall_score: float = Field(..., description="Overall code quality score (0-100)")
    issues: List[Dict[str, Any]] = Field(..., description="Issues found during review")
    suggestions: List[str] = Field(..., description="Improvement suggestions")
    security_issues: List[Dict[str, Any]] = Field(default_factory=list)
    performance_issues: List[Dict[str, Any]] = Field(default_factory=list)
    style_issues: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class DocumentationRequest(BaseModel):
    """Request model for documentation generation."""
    code: str = Field(..., description="Source code to document")
    language: Language = Field(..., description="Programming language")
    doc_type: str = Field(default="docstring", description="Type of documentation to generate")
    style: Optional[str] = Field(default="google", description="Documentation style")
    context: Optional[str] = Field(None, description="Additional context")


class DocumentationResponse(BaseModel):
    """Response model for documentation generation."""
    task_id: str = Field(..., description="Unique task identifier")
    documented_code: str = Field(..., description="Code with generated documentation")
    docstrings: List[Dict[str, Any]] = Field(..., description="Generated docstrings")
    readme_content: Optional[str] = Field(None, description="README content if requested")
    api_docs: Optional[str] = Field(None, description="API documentation if requested")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AgentRequest(BaseModel):
    """Request model for multi-agent operations."""
    task_description: str = Field(..., description="Task description for agents")
    agents: List[str] = Field(..., description="List of agents to involve")
    context: Optional[Dict[str, Any]] = Field(None, description="Context for agents")
    priority: str = Field(default="normal", description="Task priority")


class AgentResponse(BaseModel):
    """Response model for multi-agent operations."""
    task_id: str = Field(..., description="Unique task identifier")
    workflow_id: str = Field(..., description="Workflow identifier")
    agent_results: Dict[str, Any] = Field(..., description="Results from each agent")
    final_result: str = Field(..., description="Final consolidated result")
    workflow_status: str = Field(..., description="Workflow status")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Service version")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    uptime: float = Field(..., description="Service uptime in seconds")
    components: Dict[str, str] = Field(..., description="Component status")


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error message")
    error_code: str = Field(..., description="Error code")
    details: Optional[Dict[str, Any]] = Field(None, description="Error details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class FileUploadResponse(BaseModel):
    """File upload response model."""
    file_id: str = Field(..., description="Unique file identifier")
    filename: str = Field(..., description="Original filename")
    size: int = Field(..., description="File size in bytes")
    language: Language = Field(..., description="Detected programming language")
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
