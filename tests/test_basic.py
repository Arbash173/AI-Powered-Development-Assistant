"""
Basic tests for the AI-Powered Development Assistant.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch
from src.chains.base_chain import CodeGenerationChain, CodeReviewChain
from src.rag.embeddings import CodeEmbeddingManager
from src.utils.code_parser import CodeParser
from src.api.models import CodeRequest, Language


class TestCodeGenerationChain:
    """Test code generation chain functionality."""
    
    def test_code_generation_chain_initialization(self):
        """Test that the code generation chain can be initialized."""
        mock_llm = Mock()
        chain = CodeGenerationChain(llm=mock_llm)
        
        assert chain is not None
        assert chain.input_keys == ["language", "requirements", "context"]
        assert chain.output_keys == ["result"]
    
    def test_code_generation_chain_validation(self):
        """Test input validation in code generation chain."""
        mock_llm = Mock()
        chain = CodeGenerationChain(llm=mock_llm)
        
        # Test with missing required keys
        with pytest.raises(ValueError):
            chain._validate_inputs({"language": "python"})
        
        # Test with all required keys
        try:
            chain._validate_inputs({
                "language": "python",
                "requirements": "test",
                "context": "test"
            })
        except ValueError:
            pytest.fail("Should not raise ValueError with valid inputs")


class TestCodeReviewChain:
    """Test code review chain functionality."""
    
    def test_code_review_chain_initialization(self):
        """Test that the code review chain can be initialized."""
        mock_llm = Mock()
        chain = CodeReviewChain(llm=mock_llm)
        
        assert chain is not None
        assert chain.input_keys == ["language", "code", "review_criteria"]
        assert chain.output_keys == ["result"]


class TestCodeEmbeddingManager:
    """Test code embedding manager functionality."""
    
    @pytest.mark.asyncio
    async def test_embedding_manager_initialization(self):
        """Test that the embedding manager can be initialized."""
        with patch('src.config.settings.settings.openai_api_key', 'test_key'):
            manager = CodeEmbeddingManager()
            assert manager is not None
    
    def test_similarity_calculation(self):
        """Test similarity calculation between embeddings."""
        manager = CodeEmbeddingManager()
        
        # Test with identical embeddings
        embedding1 = [1.0, 0.0, 0.0]
        embedding2 = [1.0, 0.0, 0.0]
        similarity = manager.calculate_similarity(embedding1, embedding2)
        assert similarity == 1.0
        
        # Test with orthogonal embeddings
        embedding1 = [1.0, 0.0, 0.0]
        embedding2 = [0.0, 1.0, 0.0]
        similarity = manager.calculate_similarity(embedding1, embedding2)
        assert similarity == 0.0


class TestCodeParser:
    """Test code parser functionality."""
    
    def test_code_parser_initialization(self):
        """Test that the code parser can be initialized."""
        parser = CodeParser()
        assert parser is not None
    
    def test_python_code_parsing(self):
        """Test parsing of Python code."""
        parser = CodeParser()
        
        code = """
import os
from typing import List

def fibonacci(n: int) -> int:
    \"\"\"Calculate fibonacci number.\"\"\"
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

class Calculator:
    \"\"\"Simple calculator class.\"\"\"
    
    def add(self, a: int, b: int) -> int:
        return a + b
"""
        
        result = parser.parse_python_code(code)
        
        assert result["language"] == "python"
        assert len(result["functions"]) == 1
        assert len(result["classes"]) == 1
        assert len(result["imports"]) == 2
        
        # Check function details
        func = result["functions"][0]
        assert func["name"] == "fibonacci"
        assert func["docstring"] == "Calculate fibonacci number."
        
        # Check class details
        cls = result["classes"][0]
        assert cls["name"] == "Calculator"
        assert cls["docstring"] == "Simple calculator class."
    
    def test_code_smell_detection(self):
        """Test code smell detection."""
        parser = CodeParser()
        
        code = """
def very_long_function_signature_with_many_parameters(param1, param2, param3, param4, param5, param6, param7, param8, param9, param10):
    # TODO: Implement this function
    magic_number = 1000
    return magic_number
"""
        
        smells = parser.detect_code_smells(code)
        
        # Should detect long function signature
        long_func_smells = [s for s in smells if s["type"] == "long_function_signature"]
        assert len(long_func_smells) > 0
        
        # Should detect magic number
        magic_number_smells = [s for s in smells if s["type"] == "magic_number"]
        assert len(magic_number_smells) > 0
        
        # Should detect TODO comment
        todo_smells = [s for s in smells if s["type"] == "todo_comment"]
        assert len(todo_smells) > 0
    
    def test_dependency_extraction(self):
        """Test dependency extraction from Python code."""
        parser = CodeParser()
        
        code = """
import requests
from fastapi import FastAPI
import os
from typing import List
"""
        
        dependencies = parser.extract_dependencies(code)
        
        assert "requests" in dependencies
        assert "fastapi" in dependencies
        assert "os" not in dependencies  # Built-in module
        assert "typing" not in dependencies  # Built-in module


class TestAPIModels:
    """Test API model validation."""
    
    def test_code_request_validation(self):
        """Test CodeRequest model validation."""
        # Valid request
        request = CodeRequest(
            task_type="code_generation",
            language=Language.PYTHON,
            requirements="Create a function to calculate fibonacci numbers"
        )
        assert request.requirements == "Create a function to calculate fibonacci numbers"
        assert request.language == Language.PYTHON
    
    def test_code_request_validation_error(self):
        """Test CodeRequest model validation with invalid data."""
        # Test with content too large
        large_content = "x" * 100001  # Over 100KB limit
        
        with pytest.raises(ValueError):
            CodeRequest(
                task_type="code_generation",
                language=Language.PYTHON,
                code=large_content
            )


@pytest.mark.asyncio
async def test_async_functionality():
    """Test async functionality."""
    # This is a placeholder for async tests
    # In a real implementation, you would test async functions here
    await asyncio.sleep(0.1)
    assert True


if __name__ == "__main__":
    pytest.main([__file__])
