# Contributing to JSON ↔ Text RAG API

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/json-rag-tool.git`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Test your changes thoroughly
6. Commit with clear messages: `git commit -m "Add: feature description"`
7. Push to your fork: `git push origin feature/your-feature-name`
8. Open a Pull Request

## Development Setup

### Prerequisites
- Docker and Docker Compose
- Python 3.12+
- Git

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

### Docker Development
```bash
# Start services
docker compose up

# View logs
docker compose logs -f rag-api

# Restart after changes
docker compose restart rag-api
```

## Code Style

- Follow PEP 8 guidelines for Python code
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and concise
- Add comments for complex logic

## Testing

Before submitting a PR:

1. **Test API endpoints**:
```bash
# Health check
curl http://localhost:8001/health

# Test text-to-json
curl -X POST http://localhost:8001/text-to-json \
  -H "Content-Type: application/json" \
  -d '{"text":"A user profile with name and age"}'

# Test json-to-text
curl -X POST http://localhost:8001/json-to-text \
  -H "Content-Type: application/json" \
  -d '{"json_str":"{\"name\":\"John\",\"age\":30}"}'
```

2. **Verify ingestion**:
```bash
curl -X POST http://localhost:8001/ingest-paired
```

3. **Check prompt history**:
```bash
curl http://localhost:8001/prompt-history
```

## Pull Request Guidelines

### PR Title Format
- `Add: [description]` - New features
- `Fix: [description]` - Bug fixes
- `Update: [description]` - Updates to existing features
- `Docs: [description]` - Documentation changes
- `Refactor: [description]` - Code refactoring

### PR Description
Include:
- What changes were made
- Why the changes were necessary
- How to test the changes
- Any breaking changes
- Related issues (if applicable)

### Checklist
- [ ] Code follows project style guidelines
- [ ] Changes have been tested locally
- [ ] Documentation updated (if needed)
- [ ] No breaking changes (or clearly documented)
- [ ] Commit messages are clear and descriptive

## Areas for Contribution

### Features
- GPU acceleration support
- Additional LLM model support
- Batch processing endpoints
- API authentication
- Rate limiting
- Caching layer
- Web UI for testing

### Improvements
- Performance optimization
- Better error handling
- Enhanced logging
- Metrics and monitoring
- Unit tests
- Integration tests

### Documentation
- API usage examples
- Architecture diagrams
- Deployment guides
- Performance tuning tips
- Troubleshooting guides

## Reporting Issues

When reporting issues, include:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Docker version, etc.)
- Relevant logs or error messages

## Questions?

Feel free to open an issue for:
- Feature requests
- Bug reports
- Questions about usage
- Suggestions for improvements

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help others learn and grow

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing! 🎉
