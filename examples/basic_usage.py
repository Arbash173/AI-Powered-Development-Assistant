"""
Basic usage example for the AI-Powered Development Assistant.

This script demonstrates how to use the main features of the assistant.
"""

import asyncio
import json
from src.chains.base_chain import CodeGenerationChain, CodeReviewChain, DocumentationChain
from src.rag.embeddings import CodeEmbeddingManager
from src.utils.code_parser import CodeParser
from src.api.models import CodeRequest, Language
from langchain_openai import ChatOpenAI


async def main():
    """Main function demonstrating the assistant capabilities."""
    
    print("🤖 AI-Powered Development Assistant - Basic Usage Example")
    print("=" * 60)
    
    # Initialize components
    print("\n1. Initializing components...")
    
    # Note: In a real scenario, you would load these from environment variables
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",  # Using a faster model for demo
        temperature=0.1,
        max_tokens=2000
    )
    
    # Initialize chains
    code_gen_chain = CodeGenerationChain(llm=llm)
    code_review_chain = CodeReviewChain(llm=llm)
    doc_chain = DocumentationChain(llm=llm)
    
    # Initialize utilities
    code_parser = CodeParser()
    embedding_manager = CodeEmbeddingManager()
    
    print("✅ Components initialized successfully!")
    
    # Example 1: Code Generation
    print("\n2. Code Generation Example")
    print("-" * 30)
    
    sample_code = """
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
"""
    
    print("Generating optimized Fibonacci function...")
    
    try:
        result = code_gen_chain.run({
            "language": "python",
            "requirements": "Create an optimized version of the fibonacci function with memoization",
            "context": "The original function is inefficient for large numbers"
        })
        
        print("Generated Code:")
        print(result)
        
    except Exception as e:
        print(f"❌ Code generation failed: {e}")
        print("(This is expected if OpenAI API key is not configured)")
    
    # Example 2: Code Review
    print("\n3. Code Review Example")
    print("-" * 30)
    
    code_to_review = """
def process_user_data(user_input):
    # Process user data without validation
    result = user_input.split(',')
    return result

def calculate_total(items):
    total = 0
    for item in items:
        total += item  # Potential issue with non-numeric items
    return total
"""
    
    print("Reviewing sample code for issues...")
    
    try:
        review_result = code_review_chain.run({
            "language": "python",
            "code": code_to_review,
            "review_criteria": "security, performance, style"
        })
        
        print("Code Review Results:")
        print(review_result)
        
    except Exception as e:
        print(f"❌ Code review failed: {e}")
        print("(This is expected if OpenAI API key is not configured)")
    
    # Example 3: Code Parsing
    print("\n4. Code Parsing Example")
    print("-" * 30)
    
    sample_python_code = """
import requests
from typing import List, Dict

def fetch_data(url: str) -> Dict[str, any]:
    \"\"\"Fetch data from the given URL.\"\"\"
    response = requests.get(url)
    return response.json()

class DataProcessor:
    \"\"\"Process data from various sources.\"\"\"
    
    def __init__(self, config: Dict[str, any]):
        self.config = config
    
    def process(self, data: List[Dict]) -> List[Dict]:
        \"\"\"Process the input data.\"\"\"
        return [item for item in data if item.get('active')]
"""
    
    print("Parsing Python code structure...")
    
    parsed_result = code_parser.parse_python_code(sample_python_code)
    
    print("Parsing Results:")
    print(f"  - Functions: {len(parsed_result.get('functions', []))}")
    print(f"  - Classes: {len(parsed_result.get('classes', []))}")
    print(f"  - Imports: {len(parsed_result.get('imports', []))}")
    print(f"  - Lines of code: {parsed_result.get('lines_of_code', 0)}")
    
    # Show function details
    for func in parsed_result.get('functions', []):
        print(f"  - Function: {func['name']} (line {func['line_number']})")
    
    # Show class details
    for cls in parsed_result.get('classes', []):
        print(f"  - Class: {cls['name']} (line {cls['line_number']})")
    
    # Example 4: Code Smell Detection
    print("\n5. Code Smell Detection Example")
    print("-" * 30)
    
    code_with_smells = """
def very_long_function_with_many_parameters(param1, param2, param3, param4, param5, param6, param7, param8, param9, param10):
    # TODO: Refactor this function
    magic_number = 1000
    hardcoded_string = "some hardcoded value"
    return magic_number + len(hardcoded_string)
"""
    
    print("Detecting code smells...")
    
    smells = code_parser.detect_code_smells(code_with_smells)
    
    print(f"Found {len(smells)} code smells:")
    for smell in smells:
        print(f"  - {smell['type']}: {smell['description']} (severity: {smell['severity']})")
    
    # Example 5: Dependency Extraction
    print("\n6. Dependency Extraction Example")
    print("-" * 30)
    
    dependencies = code_parser.extract_dependencies(sample_python_code)
    
    print(f"Extracted dependencies: {dependencies}")
    
    # Example 6: Documentation Generation
    print("\n7. Documentation Generation Example")
    print("-" * 30)
    
    print("Generating documentation for sample code...")
    
    try:
        doc_result = doc_chain.run({
            "language": "python",
            "code": sample_python_code,
            "doc_type": "docstring",
            "style": "google"
        })
        
        print("Generated Documentation:")
        print(doc_result)
        
    except Exception as e:
        print(f"❌ Documentation generation failed: {e}")
        print("(This is expected if OpenAI API key is not configured)")
    
    # Example 7: Embedding Similarity
    print("\n8. Embedding Similarity Example")
    print("-" * 30)
    
    # Simulate embeddings (in real usage, these would come from OpenAI)
    embedding1 = [1.0, 0.0, 0.0, 0.0]
    embedding2 = [0.0, 1.0, 0.0, 0.0]
    embedding3 = [1.0, 0.0, 0.0, 0.0]  # Same as embedding1
    
    similarity1 = embedding_manager.calculate_similarity(embedding1, embedding2)
    similarity2 = embedding_manager.calculate_similarity(embedding1, embedding3)
    
    print(f"Similarity between different embeddings: {similarity1:.3f}")
    print(f"Similarity between identical embeddings: {similarity2:.3f}")
    
    print("\n" + "=" * 60)
    print("🎉 Basic usage example completed!")
    print("\nTo use the full API:")
    print("1. Set up your OpenAI API key in .env file")
    print("2. Run: python -m src.main")
    print("3. Visit: http://localhost:8000/docs")
    print("4. Try the interactive API endpoints!")


if __name__ == "__main__":
    asyncio.run(main())
