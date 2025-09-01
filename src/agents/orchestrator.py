"""
Orchestrator for managing multi-agent workflows using LangGraph.
"""

from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from src.agents.base_agent import (
    AgentState,
    CodeAnalyzerAgent,
    CodeGeneratorAgent,
    DocumentationAgent,
    ReviewAgent,
    OrchestratorAgent
)
from src.utils.logger import get_logger
from src.config.settings import settings


class MultiAgentOrchestrator:
    """Orchestrator for managing multi-agent workflows."""
    
    def __init__(self):
        self.logger = get_logger("MultiAgentOrchestrator")
        self.llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=settings.openai_temperature,
            max_tokens=settings.openai_max_tokens,
            api_key=settings.openai_api_key
        )
        self.workflow_graph = self._build_workflow_graph()
    
    def _build_workflow_graph(self) -> StateGraph:
        """Build the LangGraph workflow for multi-agent interactions."""
        
        # Initialize agents
        code_analyzer = CodeAnalyzerAgent("code_analyzer", self.llm)
        code_generator = CodeGeneratorAgent("code_generator", self.llm)
        documentation = DocumentationAgent("documentation", self.llm)
        review = ReviewAgent("review", self.llm)
        orchestrator = OrchestratorAgent("orchestrator", self.llm)
        
        # Create state graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("code_analyzer", code_analyzer.process)
        workflow.add_node("code_generator", code_generator.process)
        workflow.add_node("documentation", documentation.process)
        workflow.add_node("review", review.process)
        workflow.add_node("orchestrator", orchestrator.process)
        
        # Add edges
        workflow.add_edge("code_analyzer", "orchestrator")
        workflow.add_edge("code_generator", "orchestrator")
        workflow.add_edge("documentation", "orchestrator")
        workflow.add_edge("review", "orchestrator")
        workflow.add_edge("orchestrator", END)
        
        # Set entry point
        workflow.set_entry_point("orchestrator")
        
        return workflow.compile()
    
    async def execute_workflow(
        self,
        task_description: str,
        agents: List[str],
        context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Execute a multi-agent workflow."""
        
        try:
            self.logger.info(f"Starting workflow for task: {task_description}")
            
            # Initialize state
            initial_state = AgentState(
                task_description=task_description,
                current_agent="orchestrator",
                agent_results={},
                context=context or {},
                workflow_status="running",
                required_agents=agents
            )
            
            # Execute workflow
            result = await self.workflow_graph.ainvoke(initial_state)
            
            self.logger.info("Workflow completed successfully")
            
            return {
                "task_id": self._generate_task_id(),
                "workflow_id": self._generate_workflow_id(),
                "status": result.workflow_status,
                "agent_results": result.agent_results,
                "final_result": result.final_result,
                "error": result.error
            }
            
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {e}")
            raise
    
    def execute_simple_workflow(
        self,
        task_description: str,
        agents: List[str],
        context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Execute a simple workflow without async."""
        
        try:
            self.logger.info(f"Starting simple workflow for task: {task_description}")
            
            # Initialize state
            initial_state = AgentState(
                task_description=task_description,
                current_agent="orchestrator",
                agent_results={},
                context=context or {},
                workflow_status="running",
                required_agents=agents
            )
            
            # Execute workflow
            result = self.workflow_graph.invoke(initial_state)
            
            self.logger.info("Simple workflow completed successfully")
            
            return {
                "task_id": self._generate_task_id(),
                "workflow_id": self._generate_workflow_id(),
                "status": result.workflow_status,
                "agent_results": result.agent_results,
                "final_result": result.final_result,
                "error": result.error
            }
            
        except Exception as e:
            self.logger.error(f"Simple workflow execution failed: {e}")
            raise
    
    def _generate_task_id(self) -> str:
        """Generate a unique task ID."""
        import uuid
        return str(uuid.uuid4())
    
    def _generate_workflow_id(self) -> str:
        """Generate a unique workflow ID."""
        import uuid
        return f"workflow_{uuid.uuid4().hex[:8]}"
    
    def get_available_agents(self) -> List[str]:
        """Get list of available agents."""
        return [
            "code_analyzer",
            "code_generator", 
            "documentation",
            "review",
            "orchestrator"
        ]
    
    def validate_agents(self, agents: List[str]) -> bool:
        """Validate that requested agents are available."""
        available_agents = self.get_available_agents()
        return all(agent in available_agents for agent in agents)


class WorkflowManager:
    """Manager for handling multiple workflows and their states."""
    
    def __init__(self):
        self.logger = get_logger("WorkflowManager")
        self.orchestrator = MultiAgentOrchestrator()
        self.active_workflows: Dict[str, Dict[str, Any]] = {}
    
    async def create_workflow(
        self,
        task_description: str,
        agents: List[str],
        context: Dict[str, Any] = None
    ) -> str:
        """Create a new workflow and return its ID."""
        
        # Validate agents
        if not self.orchestrator.validate_agents(agents):
            raise ValueError(f"Invalid agents: {agents}")
        
        # Generate workflow ID
        workflow_id = self.orchestrator._generate_workflow_id()
        
        # Store workflow info
        self.active_workflows[workflow_id] = {
            "task_description": task_description,
            "agents": agents,
            "context": context or {},
            "status": "created",
            "created_at": self._get_timestamp()
        }
        
        self.logger.info(f"Created workflow {workflow_id}")
        return workflow_id
    
    async def execute_workflow(self, workflow_id: str) -> Dict[str, Any]:
        """Execute a specific workflow."""
        
        if workflow_id not in self.active_workflows:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        workflow_info = self.active_workflows[workflow_id]
        
        # Update status
        workflow_info["status"] = "running"
        workflow_info["started_at"] = self._get_timestamp()
        
        try:
            # Execute workflow
            result = await self.orchestrator.execute_workflow(
                task_description=workflow_info["task_description"],
                agents=workflow_info["agents"],
                context=workflow_info["context"]
            )
            
            # Update workflow info
            workflow_info.update(result)
            workflow_info["status"] = "completed"
            workflow_info["completed_at"] = self._get_timestamp()
            
            self.logger.info(f"Workflow {workflow_id} completed successfully")
            return result
            
        except Exception as e:
            workflow_info["status"] = "failed"
            workflow_info["error"] = str(e)
            workflow_info["failed_at"] = self._get_timestamp()
            
            self.logger.error(f"Workflow {workflow_id} failed: {e}")
            raise
    
    def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        """Get the status of a specific workflow."""
        
        if workflow_id not in self.active_workflows:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        return self.active_workflows[workflow_id]
    
    def list_workflows(self) -> List[Dict[str, Any]]:
        """List all workflows."""
        return [
            {"workflow_id": wf_id, **wf_info}
            for wf_id, wf_info in self.active_workflows.items()
        ]
    
    def _get_timestamp(self) -> str:
        """Get current timestamp."""
        from datetime import datetime
        return datetime.utcnow().isoformat()
