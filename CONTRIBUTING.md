# Contributing to PapyrusLab

Thank you for your interest in contributing to PapyrusLab! We welcome all contributions, whether they're bug reports, feature requests, documentation improvements, or code contributions.

PapyrusLab v0.1.1 is experimental Alpha software. Manual validation was on
macOS Apple Silicon (MacBook Air M5); Windows and Linux remain unvalidated.
PapyrusLab has no official affiliation with the Vesuvius Challenge.

## Code of Conduct

Please be respectful and constructive in all interactions with other community members.

## Development Setup

### Prerequisites

- Python 3.12+
- Git
- Homebrew (macOS)

### Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/SpeedCraftTV/PapyrusLab.git
   cd PapyrusLab
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install development dependencies:**
   ```bash
   pip install -e ".[dev]"
   ```

## Development Workflow

### Before Starting

Always create a new branch for your work:
```bash
git checkout -b feature/your-feature-name
```

### Code Quality

Before committing, ensure your code passes all checks:

```bash
# Format code
black .

# Lint
ruff check . --fix

# Type check
mypy papyruslab

# Run tests
pytest
```

### Writing Tests

Add tests for all new functionality in `tests/unit/` or `tests/integration/`:

```bash
pytest tests/unit/test_your_feature.py -v
```

### Commit Guidelines

Use clear, descriptive commit messages:

```
[type] Brief description

Longer explanation if needed.

Type: feat, fix, docs, style, refactor, test, chore
```

Example:
```
[feat] Add brightness adjustment slider to processing panel

Implements brightness control in the processing panel with
real-time preview. Maintains non-destructive processing paradigm.

Closes #42
```

## Pull Request Process

1. Push your branch to GitHub
2. Create a Pull Request with:
   - Clear description of changes
   - Reference to related issues
   - Screenshots if UI changes
3. Ensure all CI checks pass
4. Request review from maintainers
5. Address feedback

## Code Style

- Follow PEP 8
- Use type hints
- Write docstrings (Google style)
- Maximum line length: 100 characters
- Use `black` for formatting

## Documentation

Update documentation for:
- New features (README.md)
- API changes (docstrings)
- Configuration options
- Building/running instructions

## Reporting Issues

When reporting a bug, include:

1. Python version
2. Operating system
3. Steps to reproduce
4. Expected behavior
5. Actual behavior
6. Error messages/logs
7. Screenshots if applicable

## Questions?

- 💬 Ask on [GitHub Discussions](https://github.com/SpeedCraftTV/PapyrusLab/discussions)
- 🐛 Check [existing issues](https://github.com/SpeedCraftTV/PapyrusLab/issues)

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Happy coding! We appreciate your contributions.** 🙏
