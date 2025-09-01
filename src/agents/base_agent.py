"""
Base agent class for the multi-agent system using LangGraph.
"""

from typing import Dict, Any, List, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass
from langchain.schema import BaseLanguageModel
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from src.utils.logger import get_logger
from src.config.settings import settings


@dataclass
class AgentState:
    """State object for agent interactions."""
    task_description: str
    current_agent: str
    agent_results: Dict[str, Any]
    context: Dict[str, Any]
    workflow_status: str
    error: Optional[str] = None
    final_result: Optional[str] = None


class BaseAgent(ABC):
    """Base class for all agents in the multi-agent system."""
    
    def __init__(self, name: str, llm: BaseLanguageModel, **kwargs):
        self.name = name
        self.llm = llm
        self.logger = get_logger(f"Agent.{name}")
        self.tools = []
        self._setup_tools()
    
    @abstractmethod
    def _setup_tools(self) -> None:
        """Setup agent-specific tools."""
        pass
    
    @abstractmethod
    def process(self, state: AgentState) -> AgentState:
        """Process the current state and return updated state."""
        pass
    
    def should_continue(self, state: AgentState) -> bool:
        """Determine if the workflow should continue."""
        return state.workflow_status != "completed" and not state.error
    
    def get_next_agent(self, state: AgentState) -> str:
        """Determine the next agent in the workflow."""
        # Default implementation - can be overridden by specific agents
        return "orchestrator"


class CodeAnalyzerAgent(BaseAgent):
    """Agent responsible for analyzing code structure and patterns."""
    
    def _setup_tools(self) -> None:
        """Setup code analysis tools."""
        # Add code analysis specific tools here
        pass
    
    def process(self, state: AgentState) -> AgentState:
        """Analyze code and extract structural information."""
        try:
            self.logger.info(f"CodeAnalyzerAgent processing task: {state.task_description}")
            
            # Extract code from context
            code = state.context.get("code", "")
            language = state.context.get("language", "python")
            
            # Perform code analysis
            analysis_result = self._analyze_code(code, language)
            
            # Update state
            state.agent_results[self.name] = analysis_result
            state.context["code_analysis"] = analysis_result
            state.current_agent = self.get_next_agent(state)
            
            self.logger.info("CodeAnalyzerAgent completed successfully")
            return state
            
        except Exception as e:
            self.logger.error(f"CodeAnalyzerAgent failed: {e}")
            state.error = str(e)
            return state
    
    def _analyze_code(self, code: str, language: str) -> Dict[str, Any]:
        """Analyze code structure and extract patterns."""
        # This would implement actual code analysis logic
        # For now, return a basic structure
        return {
            "language": language,
            "lines_of_code": len(code.split('\n')),
            "functions": self._extract_functions(code, language),
            "classes": self._extract_classes(code, language),
            "imports": self._extract_imports(code, language),
            "complexity_score": self._calculate_complexity(code),
            "patterns": self._identify_patterns(code, language)
        }
    
    def _extract_functions(self, code: str, language: str) -> List[Dict[str, Any]]:
        """Extract function information from code."""
        # Implementation would use AST parsing
        return []
    
    def _extract_classes(self, code: str, language: str) -> List[Dict[str, Any]]:
        """Extract class information from code."""
        # Implementation would use AST parsing
        return []
    
    def _extract_imports(self, code: str, language: str) -> List[str]:
        """Extract import statements from code."""
        # Implementation would use AST parsing
        return []
    
    def _calculate_complexity(self, code: str) -> float:
        """Calculate code complexity score."""
        # Implementation would use cyclomatic complexity
        return 1.0
    
    def _identify_patterns(self, code: str, language: str) -> List[str]:
        """Identify common patterns in the code."""
        # Implementation would identify design patterns, anti-patterns, etc.
        return []


class CodeGeneratorAgent(BaseAgent):
    """Agent responsible for generating code based on requirements."""
    
    def _setup_tools(self) -> None:
        """Setup code generation tools."""
        # Add code generation specific tools here
        pass
    
    def process(self, state: AgentState) -> AgentState:
        """Generate code based on requirements and context."""
        try:
            self.logger.info(f"CodeGeneratorAgent processing task: {state.task_description}")
            
            # Get requirements and context
            requirements = state.task_description
            context = state.context.get("code_analysis", {})
            language = context.get("language", "python")
            
            # Generate code
            generated_code = self._generate_code(requirements, context, language)
            
            # Update state
            state.agent_results[self.name] = {
                "generated_code": generated_code,
                "language": language,
                "requirements": requirements
            }
            state.context["generated_code"] = generated_code
            state.current_agent = self.get_next_agent(state)
            
            self.logger.info("CodeGeneratorAgent completed successfully")
            return state
            
        except Exception as e:
            self.logger.error(f"CodeGeneratorAgent failed: {e}")
            state.error = str(e)
            return state
    
    def _generate_code(self, requirements: str, context: Dict[str, Any], language: str) -> str:
        """Generate code based on requirements and context."""
        # This would use the CodeGenerationChain
        prompt = f"""
Generate code based on the following requirements:
{requirements}

Context from code analysis:
{context}

Language: {language}

Please provide complete, working code that meets the requirements.
"""
        
        # Use LLM to generate code
        response = self.llm.predict(prompt)
        return response


class DocumentationAgent(BaseAgent):
    """Agent responsible for generating documentation."""
    
    def _setup_tools(self) -> None:
        """Setup documentation tools."""
        # Add documentation specific tools here
        pass
    
    def process(self, state: AgentState) -> AgentState:
        """Generate documentation for code."""
        try:
            self.logger.info(f"DocumentationAgent processing task: {state.task_description}")
            
            # Get code and context
            code = state.context.get("generated_code", state.context.get("code", ""))
            language = state.context.get("language", "python")
            
            # Generate documentation
            documentation = self._generate_documentation(code, language)
            
            # Update state
            state.agent_results[self.name] = {
                "documentation": documentation,
                "language": language
            }
            state.context["documentation"] = documentation
            state.current_agent = self.get_next_agent(state)
            
            self.logger.info("DocumentationAgent completed successfully")
            return state
            
        except Exception as e:
            self.logger.error(f"DocumentationAgent failed: {e}")
            state.error = str(e)
            return state
    
    def _generate_documentation(self, code: str, language: str) -> Dict[str, Any]:
        """Generate comprehensive documentation."""
        # This would use the DocumentationChain
        prompt = f"""
Generate comprehensive documentation for the following code:

Language: {language}
Code:
{code}

Please provide:
1. Function/class docstrings
2. README content
3. API documentation
4. Usage examples
"""
        
        # Use LLM to generate documentation
        response = self.llm.predict(prompt)
        
        return {
            "docstrings": response,
            "readme": f"# Generated Documentation\n\n{response}",
            "api_docs": response
        }


class ReviewAgent(BaseAgent):
    """Agent responsible for reviewing code and providing feedback."""
    
    def _setup_tools(self) -> None:
        """Setup review tools."""
        # Add review specific tools here
        pass
    
    def process(self, state: AgentState) -> AgentState:
        """Review code and provide feedback."""
        try:
            self.logger.info(f"ReviewAgent processing task: {state.task_description}")
            
            # Get code to review
            code = state.context.get("generated_code", state.context.get("code", ""))
            language = state.context.get("language", "python")
            
            # Review code
            review_result = self._review_code(code, language)
            
            # Update state
            state.agent_results[self.name] = review_result
            state.context["review_result"] = review_result
            state.current_agent = self.get_next_agent(state)
            
            self.logger.info("ReviewAgent completed successfully")
            return state
            
        except Exception as e:
            self.logger.error(f"ReviewAgent failed: {e}")
            state.error = str(e)
            return state
    
    def _review_code(self, code: str, language: str) -> Dict[str, Any]:
        """Review code and provide comprehensive feedback."""
        # This would use the CodeReviewChain
        prompt = f"""
Review the following code and provide comprehensive feedback:

Language: {language}
Code:
{code}

Please provide:
1. Overall code quality score (0-100)
2. Security issues
3. Performance issues
4. Style and best practices issues
5. Improvement suggestions
6. Positive aspects
"""
        
        # Use LLM to review code
        response = self.llm.predict(prompt)
        
        return {
            "score": 85,  # This would be extracted from the response
            "issues": [],
            "suggestions": [],
            "positive_aspects": [],
            "detailed_review": response
        }


class OrchestratorAgent(BaseAgent):
    """Agent responsible for coordinating other agents and managing workflows."""
    
    def _setup_tools(self) -> None:
        """Setup orchestrator tools."""
        # Add orchestration specific tools here
        pass
    
    def process(self, state: AgentState) -> AgentState:
        """Orchestrate the workflow and determine next steps."""
        try:
            self.logger.info(f"OrchestratorAgent processing workflow")
            
            # Check if all required agents have completed
            required_agents = state.context.get("required_agents", [])
            completed_agents = list(state.agent_results.keys())
            
            if len(completed_agents) >= len(required_agents):
                # All agents completed, finalize the result
                final_result = self._consolidate_results(state.agent_results)
                state.final_result = final_result
                state.workflow_status = "completed"
                state.current_agent = END
            else:
                # Determine next agent
                next_agent = self._determine_next_agent(state)
                state.current_agent = next_agent
            
            self.logger.info("OrchestratorAgent completed successfully")
            return state
            
        except Exception as e:
            self.logger.error(f"OrchestratorAgent failed: {e}")
            state.error = str(e)
            return state
    
    def _consolidate_results(self, agent_results: Dict[str, Any]) -> str:
        """Consolidate results from all agents into a final output."""
        consolidated = []
        
        for agent_name, result in agent_results.items():
            consolidated.append(f"## {agent_name} Results\n")
            consolidated.append(str(result))
            consolidated.append("\n")
        
        return "\n".join(consolidated)
    
    def _determine_next_agent(self, state: AgentState) -> str:
        """Determine the next agent based on current state."""
        # Simple round-robin for now, could be more sophisticated
        agent_sequence = ["code_analyzer", "code_generator", "documentation", "review"]
        current_index = 0
        
        for i, agent in enumerate(agent_sequence):
            if agent not in state.agent_results:
                current_index = i
                break
        
        return agent_sequence[current_index] if current_index < len(agent_sequence) else END
