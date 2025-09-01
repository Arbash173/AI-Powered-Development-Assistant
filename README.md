# AI-Powered Development Assistant

A comprehensive coding assistant that leverages LangChain and LangGraph for agentic workflows, implements RAG pipelines for context-aware code suggestions, and features multi-agent architectures for automated code review and documentation generation.

## 🚀 Features

### Core Capabilities
- **Code Generation**: Generate production-ready code based on requirements and context
- **Code Review**: Automated code review with security, performance, and style analysis
- **Documentation**: Generate comprehensive documentation for code
- **Bug Detection**: Identify potential bugs and issues in code
- **Multi-Agent Workflows**: Coordinate multiple AI agents for complex tasks
- **RAG Pipeline**: Context-aware suggestions using vector embeddings
- **File Management**: Upload and manage code files in the vector store

### Supported Languages
- Python
- JavaScript/TypeScript
- Java
- C++
- Go
- Rust

### Multi-Agent System
- **Code Analyzer Agent**: Reviews and analyzes code structure
- **Code Generator Agent**: Creates new code based on requirements
- **Documentation Agent**: Generates comprehensive documentation
- **Review Agent**: Performs automated code reviews
- **Orchestrator Agent**: Coordinates between agents and manages workflows

## 🏗️ Architecture

```
src/
├── agents/           # Multi-agent system using LangGraph
│   ├── base_agent.py
│   └── orchestrator.py
├── api/              # FastAPI endpoints and models
│   ├── endpoints.py
│   └── models.py
├── chains/           # LangChain custom chains
│   └── base_chain.py
├── config/           # Configuration management
│   └── settings.py
├── rag/              # RAG pipeline implementation
│   ├── embeddings.py
│   └── vector_store.py
├── utils/            # Utility functions
│   └── logger.py
└── main.py           # FastAPI application entry point
```

## 📋 Prerequisites

- Python 3.8+
- OpenAI API key
- ChromaDB (for vector storage)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd AI-Powered-Development-Assistant
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp env.example .env
   # Edit .env with your configuration
   ```

5. **Configure your OpenAI API key**
   ```bash
   # In .env file
   OPENAI_API_KEY=your_actual_openai_api_key_here
   SECRET_KEY=your_long_random_secret_key_here
   ```

## 🚀 Quick Start

1. **Start the application**
   ```bash
   python -m src.main
   ```

2. **Access the API documentation**
   - Open your browser and go to: `http://localhost:8000/docs`
   - Interactive API documentation with Swagger UI

3. **Check health status**
   ```bash
   curl http://localhost:8000/api/v1/health
   ```

## 📚 API Usage Examples

### Code Generation

```python
import requests

# Generate Python code
response = requests.post("http://localhost:8000/api/v1/code/generate", json={
    "task_type": "code_generation",
    "language": "python",
    "requirements": "Create a function to calculate fibonacci numbers",
    "context": "Use memoization for better performance"
})

print(response.json())
```

### Code Review

```python
# Review code
response = requests.post("http://localhost:8000/api/v1/code/review", json={
    "code": """
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
    """,
    "language": "python",
    "review_criteria": ["security", "performance", "style"]
})

print(response.json())
```

### Multi-Agent Workflow

```python
# Execute multi-agent workflow
response = requests.post("http://localhost:8000/api/v1/agents/execute", json={
    "task_description": "Create a REST API with authentication",
    "agents": ["code_analyzer", "code_generator", "documentation", "review"],
    "context": {
        "framework": "FastAPI",
        "language": "python"
    }
})

print(response.json())
```

### File Upload and RAG

```python
# Upload a code file
with open("example.py", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/files/upload",
        files={"file": f}
    )

# Search for similar code
response = requests.get("http://localhost:8000/api/v1/rag/search", params={
    "query": "authentication middleware",
    "language": "python",
    "top_k": 5
})

print(response.json())
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DEBUG` | Enable debug mode | `false` |
| `OPENAI_API_KEY` | Your OpenAI API key | Required |
| `OPENAI_MODEL` | OpenAI model to use | `gpt-4` |
| `VECTOR_DB_TYPE` | Vector database type | `chroma` |
| `CHROMA_PERSIST_DIRECTORY` | ChromaDB storage path | `./chroma_db` |
| `MAX_FILE_SIZE_MB` | Maximum file upload size | `10` |

### Advanced Configuration

See `env.example` for all available configuration options.

## 🧪 Testing

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_api.py
```

## 📊 Monitoring

### Health Check
```bash
curl http://localhost:8000/api/v1/health
```

### Vector Store Statistics
```bash
curl http://localhost:8000/api/v1/rag/stats
```

### Workflow Status
```bash
curl http://localhost:8000/api/v1/workflows
```

## 🔒 Security

- Input validation and sanitization
- Rate limiting
- Secure API key management
- CORS configuration
- Trusted host middleware

## 🚀 Deployment

### Docker Deployment

1. **Build the image**
   ```bash
   docker build -t ai-dev-assistant .
   ```

2. **Run the container**
   ```bash
   docker run -p 8000:8000 --env-file .env ai-dev-assistant
   ```

### Production Deployment

1. **Set production environment variables**
   ```bash
   DEBUG=false
   LOG_LEVEL=WARNING
   ```

2. **Use a production WSGI server**
   ```bash
   gunicorn src.main:app -w 4 -k uvicorn.workers.UvicornWorker
   ```

3. **Set up reverse proxy (nginx)**
   ```nginx
   server {
       listen 80;
       server_name your-domain.com;
       
       location / {
           proxy_pass http://localhost:8000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

- **Documentation**: Check the `/docs` endpoint for interactive API documentation
- **Issues**: Report bugs and feature requests on GitHub
- **Discussions**: Join the community discussions

## 🔮 Roadmap

- [ ] WebSocket support for real-time interactions
- [ ] IDE plugin compatibility (VS Code, IntelliJ)
- [ ] Web dashboard for project overview
- [ ] Support for more programming languages
- [ ] Advanced code analysis with AST parsing
- [ ] Integration with CI/CD pipelines
- [ ] Custom fine-tuned models for specific tasks

## 📄 API Reference

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/code/generate` | POST | Generate code |
| `/api/v1/code/review` | POST | Review code |
| `/api/v1/code/documentation` | POST | Generate documentation |
| `/api/v1/code/bug-detection` | POST | Detect bugs |
| `/api/v1/agents/execute` | POST | Execute multi-agent workflow |
| `/api/v1/files/upload` | POST | Upload code file |
| `/api/v1/rag/search` | GET | Search similar code |
| `/api/v1/rag/stats` | GET | Vector store statistics |

For detailed API documentation, visit `http://localhost:8000/docs` when the server is running.
