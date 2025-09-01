"""
Base chain class for LangChain integration.
"""

from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from langchain.chains.base import Chain
from langchain.schema import BaseLanguageModel
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import BaseOutputParser
from src.utils.logger import get_logger
from src.config.settings import settings


class BaseCodeChain(Chain, ABC):
    """Base class for all code-related chains."""
    
    llm: BaseLanguageModel
    prompt: PromptTemplate
    output_parser: Optional[BaseOutputParser] = None
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = get_logger(self.__class__.__name__)
    
    @property
    def input_keys(self) -> List[str]:
        """Input keys for the chain."""
        return self.prompt.input_variables
    
    @property
    def output_keys(self) -> List[str]:
        """Output keys for the chain."""
        return ["result"]
    
    @abstractmethod
    def _call(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the chain logic."""
        pass
    
    def _validate_inputs(self, inputs: Dict[str, Any]) -> None:
        """Validate input parameters."""
        missing_keys = set(self.input_keys) - set(inputs.keys())
        if missing_keys:
            raise ValueError(f"Missing required input keys: {missing_keys}")
    
    def _format_output(self, result: str) -> Dict[str, Any]:
        """Format the output result."""
        if self.output_parser:
            try:
                parsed_result = self.output_parser.parse(result)
                return {"result": parsed_result}
            except Exception as e:
                self.logger.warning(f"Failed to parse output: {e}")
                return {"result": result}
        return {"result": result}
    
    def _log_execution(self, inputs: Dict[str, Any], result: Dict[str, Any]) -> None:
        """Log chain execution details."""
        self.logger.info(
            f"Chain {self.__class__.__name__} executed successfully",
            inputs=len(str(inputs)),
            result_length=len(str(result.get("result", "")))
        )


class CodeGenerationChain(BaseCodeChain):
    """Chain for generating code based on requirements."""
    
    def __init__(self, llm: BaseLanguageModel, **kwargs):
        prompt = PromptTemplate(
            input_variables=["language", "requirements", "context"],
            template="""
You are an expert software developer. Generate high-quality, production-ready code based on the following requirements:

Language: {language}
Requirements: {requirements}
Context: {context}

Please provide:
1. Complete, working code
2. Brief explanation of the implementation
3. Any important considerations or notes

Code:
"""
        )
        super().__init__(llm=llm, prompt=prompt, **kwargs)
    
    def _call(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generate code based on requirements."""
        self._validate_inputs(inputs)
        
        try:
            formatted_prompt = self.prompt.format(**inputs)
            result = self.llm.predict(formatted_prompt)
            output = self._format_output(result)
            self._log_execution(inputs, output)
            return output
        except Exception as e:
            self.logger.error(f"Code generation failed: {e}")
            raise


class CodeReviewChain(BaseCodeChain):
    """Chain for reviewing code and providing feedback."""
    
    def __init__(self, llm: BaseLanguageModel, **kwargs):
        prompt = PromptTemplate(
            input_variables=["language", "code", "review_criteria"],
            template="""
You are an expert code reviewer. Review the following code and provide comprehensive feedback:

Language: {language}
Code:
{code}

Review Criteria: {review_criteria}

Please provide:
1. Overall code quality score (0-100)
2. Security issues found
3. Performance issues found
4. Style and best practices issues
5. Specific suggestions for improvement
6. Positive aspects of the code

Format your response as JSON with the following structure:
{{
    "score": <number>,
    "security_issues": [<list of security issues>],
    "performance_issues": [<list of performance issues>],
    "style_issues": [<list of style issues>],
    "suggestions": [<list of improvement suggestions>],
    "positive_aspects": [<list of positive aspects>]
}}
"""
        )
        super().__init__(llm=llm, prompt=prompt, **kwargs)
    
    def _call(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Review code and provide feedback."""
        self._validate_inputs(inputs)
        
        try:
            formatted_prompt = self.prompt.format(**inputs)
            result = self.llm.predict(formatted_prompt)
            output = self._format_output(result)
            self._log_execution(inputs, output)
            return output
        except Exception as e:
            self.logger.error(f"Code review failed: {e}")
            raise


class DocumentationChain(BaseCodeChain):
    """Chain for generating documentation."""
    
    def __init__(self, llm: BaseLanguageModel, **kwargs):
        prompt = PromptTemplate(
            input_variables=["language", "code", "doc_type", "style"],
            template="""
You are an expert technical writer. Generate comprehensive documentation for the following code:

Language: {language}
Documentation Type: {doc_type}
Style: {style}

Code:
{code}

Please generate appropriate documentation following the specified style and type.
For docstrings, include them inline with the code.
For README files, provide a complete README structure.
For API documentation, provide detailed API reference.

Documentation:
"""
        )
        super().__init__(llm=llm, prompt=prompt, **kwargs)
    
    def _call(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generate documentation for code."""
        self._validate_inputs(inputs)
        
        try:
            formatted_prompt = self.prompt.format(**inputs)
            result = self.llm.predict(formatted_prompt)
            output = self._format_output(result)
            self._log_execution(inputs, output)
            return output
        except Exception as e:
            self.logger.error(f"Documentation generation failed: {e}")
            raise


class BugDetectionChain(BaseCodeChain):
    """Chain for detecting bugs and issues in code."""
    
    def __init__(self, llm: BaseLanguageModel, **kwargs):
        prompt = PromptTemplate(
            input_variables=["language", "code"],
            template="""
You are an expert software tester and debugger. Analyze the following code for potential bugs and issues:

Language: {language}
Code:
{code}

Please identify:
1. Syntax errors
2. Logic errors
3. Runtime errors
4. Edge cases that might cause issues
5. Security vulnerabilities
6. Performance bottlenecks

For each issue found, provide:
- Issue type and severity
- Line number or location
- Description of the problem
- Suggested fix

Format your response as JSON:
{{
    "bugs": [
        {{
            "type": "<issue_type>",
            "severity": "<low/medium/high/critical>",
            "location": "<line_number or description>",
            "description": "<description>",
            "fix": "<suggested fix>"
        }}
    ],
    "overall_assessment": "<overall assessment>"
}}
"""
        )
        super().__init__(llm=llm, prompt=prompt, **kwargs)
    
    def _call(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Detect bugs in code."""
        self._validate_inputs(inputs)
        
        try:
            formatted_prompt = self.prompt.format(**inputs)
            result = self.llm.predict(formatted_prompt)
            output = self._format_output(result)
            self._log_execution(inputs, output)
            return output
        except Exception as e:
            self.logger.error(f"Bug detection failed: {e}")
            raise
