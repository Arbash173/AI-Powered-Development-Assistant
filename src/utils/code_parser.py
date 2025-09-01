"""
Code parser utility for AST analysis and code structure extraction.
"""

import ast
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
from src.utils.logger import get_logger


class CodeParser:
    """Parser for analyzing code structure and extracting information."""
    
    def __init__(self):
        self.logger = get_logger("CodeParser")
    
    def parse_python_file(self, file_path: str) -> Dict[str, Any]:
        """Parse a Python file and extract structural information."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return self.parse_python_code(content, file_path)
        except Exception as e:
            self.logger.error(f"Failed to parse Python file {file_path}: {e}")
            return {}
    
    def parse_python_code(self, code: str, file_path: str = None) -> Dict[str, Any]:
        """Parse Python code and extract structural information."""
        try:
            tree = ast.parse(code)
            
            return {
                "file_path": file_path,
                "language": "python",
                "functions": self._extract_functions(tree),
                "classes": self._extract_classes(tree),
                "imports": self._extract_imports(tree),
                "variables": self._extract_variables(tree),
                "complexity": self._calculate_complexity(tree),
                "lines_of_code": len(code.split('\n')),
                "character_count": len(code)
            }
        except Exception as e:
            self.logger.error(f"Failed to parse Python code: {e}")
            return {}
    
    def _extract_functions(self, tree: ast.AST) -> List[Dict[str, Any]]:
        """Extract function information from AST."""
        functions = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                function_info = {
                    "name": node.name,
                    "line_number": node.lineno,
                    "args": self._extract_function_args(node),
                    "decorators": [self._get_decorator_name(d) for d in node.decorator_list],
                    "docstring": ast.get_docstring(node),
                    "complexity": self._calculate_function_complexity(node)
                }
                functions.append(function_info)
        
        return functions
    
    def _extract_classes(self, tree: ast.AST) -> List[Dict[str, Any]]:
        """Extract class information from AST."""
        classes = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                class_info = {
                    "name": node.name,
                    "line_number": node.lineno,
                    "bases": [self._get_base_name(base) for base in node.bases],
                    "methods": self._extract_class_methods(node),
                    "docstring": ast.get_docstring(node),
                    "complexity": self._calculate_class_complexity(node)
                }
                classes.append(class_info)
        
        return classes
    
    def _extract_imports(self, tree: ast.AST) -> List[Dict[str, Any]]:
        """Extract import information from AST."""
        imports = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append({
                        "type": "import",
                        "module": alias.name,
                        "alias": alias.asname,
                        "line_number": node.lineno
                    })
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imports.append({
                        "type": "from_import",
                        "module": node.module or "",
                        "name": alias.name,
                        "alias": alias.asname,
                        "line_number": node.lineno
                    })
        
        return imports
    
    def _extract_variables(self, tree: ast.AST) -> List[Dict[str, Any]]:
        """Extract variable assignments from AST."""
        variables = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        variables.append({
                            "name": target.id,
                            "line_number": node.lineno,
                            "value_type": self._get_value_type(node.value)
                        })
        
        return variables
    
    def _extract_function_args(self, node: ast.FunctionDef) -> List[Dict[str, Any]]:
        """Extract function arguments information."""
        args = []
        
        # Positional arguments
        for arg in node.args.args:
            args.append({
                "name": arg.arg,
                "type": "positional",
                "annotation": self._get_annotation_name(arg.annotation) if arg.annotation else None
            })
        
        # Keyword arguments
        for arg in node.args.kwonlyargs:
            args.append({
                "name": arg.arg,
                "type": "keyword",
                "annotation": self._get_annotation_name(arg.annotation) if arg.annotation else None
            })
        
        # Default arguments
        defaults = node.args.defaults
        for i, default in enumerate(defaults):
            if i < len(args):
                args[-(i+1)]["default"] = self._get_value_repr(default)
        
        return args
    
    def _extract_class_methods(self, node: ast.ClassDef) -> List[Dict[str, Any]]:
        """Extract methods from a class."""
        methods = []
        
        for child in node.body:
            if isinstance(child, ast.FunctionDef):
                method_info = {
                    "name": child.name,
                    "line_number": child.lineno,
                    "args": self._extract_function_args(child),
                    "decorators": [self._get_decorator_name(d) for d in child.decorator_list],
                    "docstring": ast.get_docstring(child),
                    "is_static": any(d.id == 'staticmethod' for d in child.decorator_list if hasattr(d, 'id')),
                    "is_class": any(d.id == 'classmethod' for d in child.decorator_list if hasattr(d, 'id'))
                }
                methods.append(method_info)
        
        return methods
    
    def _calculate_complexity(self, tree: ast.AST) -> Dict[str, int]:
        """Calculate code complexity metrics."""
        complexity = {
            "cyclomatic": 0,
            "cognitive": 0,
            "nesting_depth": 0
        }
        
        for node in ast.walk(tree):
            # Cyclomatic complexity
            if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.AsyncWith, ast.With, ast.Try, ast.ExceptHandler)):
                complexity["cyclomatic"] += 1
            
            # Cognitive complexity
            if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                complexity["cognitive"] += 1
            elif isinstance(node, ast.BoolOp):
                complexity["cognitive"] += len(node.values) - 1
        
        return complexity
    
    def _calculate_function_complexity(self, node: ast.FunctionDef) -> int:
        """Calculate complexity for a specific function."""
        complexity = 1  # Base complexity
        
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.AsyncWith, ast.With, ast.Try, ast.ExceptHandler)):
                complexity += 1
        
        return complexity
    
    def _calculate_class_complexity(self, node: ast.ClassDef) -> int:
        """Calculate complexity for a specific class."""
        complexity = 0
        
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.AsyncWith, ast.With, ast.Try, ast.ExceptHandler)):
                complexity += 1
        
        return complexity
    
    def _get_decorator_name(self, decorator: ast.expr) -> str:
        """Get the name of a decorator."""
        if isinstance(decorator, ast.Name):
            return decorator.id
        elif isinstance(decorator, ast.Attribute):
            return f"{self._get_attribute_name(decorator.value)}.{decorator.attr}"
        else:
            return str(decorator)
    
    def _get_attribute_name(self, node: ast.expr) -> str:
        """Get the full name of an attribute."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_attribute_name(node.value)}.{node.attr}"
        else:
            return str(node)
    
    def _get_base_name(self, base: ast.expr) -> str:
        """Get the name of a base class."""
        if isinstance(base, ast.Name):
            return base.id
        elif isinstance(base, ast.Attribute):
            return f"{self._get_attribute_name(base.value)}.{base.attr}"
        else:
            return str(base)
    
    def _get_annotation_name(self, annotation: ast.expr) -> str:
        """Get the name of a type annotation."""
        if isinstance(annotation, ast.Name):
            return annotation.id
        elif isinstance(annotation, ast.Attribute):
            return f"{self._get_attribute_name(annotation.value)}.{annotation.attr}"
        else:
            return str(annotation)
    
    def _get_value_type(self, value: ast.expr) -> str:
        """Get the type of a value."""
        if isinstance(value, ast.Constant):
            return type(value.value).__name__
        elif isinstance(value, ast.List):
            return "list"
        elif isinstance(value, ast.Dict):
            return "dict"
        elif isinstance(value, ast.Tuple):
            return "tuple"
        elif isinstance(value, ast.Set):
            return "set"
        else:
            return "unknown"
    
    def _get_value_repr(self, value: ast.expr) -> str:
        """Get a string representation of a value."""
        if isinstance(value, ast.Constant):
            return repr(value.value)
        elif isinstance(value, ast.Name):
            return value.id
        else:
            return str(value)
    
    def detect_code_smells(self, code: str) -> List[Dict[str, Any]]:
        """Detect common code smells in Python code."""
        smells = []
        
        # Long functions
        lines = code.split('\n')
        for i, line in enumerate(lines):
            if line.strip().startswith('def ') and len(line) > 100:
                smells.append({
                    "type": "long_function_signature",
                    "line": i + 1,
                    "description": "Function signature is too long",
                    "severity": "medium"
                })
        
        # Magic numbers
        magic_numbers = re.findall(r'\b\d{3,}\b', code)
        for match in magic_numbers:
            smells.append({
                "type": "magic_number",
                "value": match,
                "description": f"Magic number found: {match}",
                "severity": "low"
            })
        
        # TODO comments
        todo_pattern = r'#\s*TODO'
        todo_matches = re.finditer(todo_pattern, code, re.IGNORECASE)
        for match in todo_matches:
            line_number = code[:match.start()].count('\n') + 1
            smells.append({
                "type": "todo_comment",
                "line": line_number,
                "description": "TODO comment found",
                "severity": "info"
            })
        
        return smells
    
    def extract_dependencies(self, code: str) -> List[str]:
        """Extract dependencies from Python code."""
        dependencies = []
        
        try:
            tree = ast.parse(code)
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        dependencies.append(alias.name.split('.')[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        dependencies.append(node.module.split('.')[0])
            
            # Remove duplicates and built-in modules
            built_in_modules = {
                'os', 'sys', 're', 'json', 'datetime', 'time', 'random', 'math',
                'collections', 'itertools', 'functools', 'pathlib', 'typing'
            }
            
            dependencies = list(set(dependencies) - built_in_modules)
            
        except Exception as e:
            self.logger.error(f"Failed to extract dependencies: {e}")
        
        return dependencies
