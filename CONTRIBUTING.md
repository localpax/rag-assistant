# Contributing to RAG Assistant

Thank you for your interest in contributing to RAG Assistant! This document provides guidelines and instructions for contributing to the project.

## 🤝 How to Contribute

### Reporting Bugs

If you find a bug, please open an issue on GitHub with:
- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior vs. actual behavior
- Your environment (OS, Python version, GPU/CPU setup)
- Relevant logs or error messages

### Suggesting Enhancements

We welcome feature suggestions! Please open an issue with:
- A clear description of the enhancement
- Use cases and benefits
- Possible implementation approaches (if you have ideas)

### Pull Requests

1. **Fork the repository**
   ```bash
   git clone https://github.com/localpax/rag-assistant.git
   cd rag-assistant
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow the code style guidelines below
   - Add tests for new functionality
   - Update documentation as needed

4. **Test your changes**
   ```bash
   # Run tests
   python -m pytest tests/
   
   # Test the application
   python app.py
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: Brief description of your changes"
   ```
   
   Use conventional commit messages:
   - `Add:` for new features
   - `Fix:` for bug fixes
   - `Update:` for updates to existing features
   - `Docs:` for documentation changes
   - `Refactor:` for code refactoring

6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Open a Pull Request**
   - Provide a clear description of the changes
   - Reference any related issues
   - Explain the motivation and context

## 📝 Code Style Guidelines

### Python

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide
- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Use type hints for function parameters and return values
- Add docstrings for all classes and public methods

**Example:**
```python
def process_document(file_path: str, chunk_size: int = 500) -> list[str]:
    """
    Process a document and split it into chunks.
    
    Args:
        file_path: Path to the document file
        chunk_size: Maximum size of each chunk
        
    Returns:
        List of text chunks
    """
    # Implementation
    pass
```

### JavaScript

- Use ES6+ syntax
- Use 2 spaces for indentation
- Use camelCase for variables and functions
- Add JSDoc comments for complex functions

### HTML/CSS

- Use 2 spaces for indentation
- Follow semantic HTML5 conventions
- Keep CSS modular and organized

## 🧪 Testing

- Write unit tests for new functionality
- Ensure all tests pass before submitting PR
- Aim for good test coverage

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_citations.py -v
```

## 📚 Documentation

- Update README.md if you add new features
- Add inline comments for complex logic
- Update docstrings when modifying functions
- Include usage examples for new features

## 🔍 Code Review Process

1. Maintainers will review your PR
2. Address any requested changes
3. Once approved, your PR will be merged
4. Your contribution will be credited in the release notes

## 💡 Development Setup

### Prerequisites

- Python 3.10+
- Git
- Virtual environment tool (venv, conda, etc.)

### Setup Instructions

```bash
# Clone the repository
git clone https://github.com/localpax/rag-assistant.git
cd rag-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy

# Run the application
python app.py
```

### Recommended Tools

- **Black**: Code formatter (`pip install black`)
- **Flake8**: Linter (`pip install flake8`)
- **mypy**: Type checker (`pip install mypy`)

```bash
# Format code
black .

# Check linting
flake8 src/ app.py

# Type checking
mypy src/ app.py
```

## 🌟 Areas for Contribution

We especially welcome contributions in these areas:

- **New LLM Backends**: Integrate additional LLM providers
- **Document Formats**: Support for Word, Excel, PowerPoint, etc.
- **UI Improvements**: Better user experience and design
- **Performance Optimization**: Faster processing and inference
- **Testing**: Expand test coverage
- **Documentation**: Improve guides and tutorials
- **Internationalization**: Multi-language support

## 📄 License

By contributing to RAG Assistant, you agree that your contributions will be licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0).

## 🙋 Questions?

If you have questions about contributing, feel free to:
- Open an issue for discussion
- Reach out to the maintainers
- Check existing issues and pull requests

---

**Thank you for contributing to RAG Assistant!** 🚀

Your contributions help make this project better for everyone.
