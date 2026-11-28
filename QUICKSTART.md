# Quick Start Guide

**PapyrusLab v0.1.1 is experimental Alpha software.** Manual validation was performed on macOS Apple Silicon (MacBook Air M5), including a 2048 × 2048 uint16 TIFF. Windows and Linux are targets but have not been validated. PapyrusLab has no official affiliation with the Vesuvius Challenge.

## Installation

### 1. Prerequisites
- Python 3.15.2 was used for validation; the project declares Python >=3.12. Other versions have not been verified here.
- macOS Apple Silicon was manually validated; Windows and Linux have not been validated.
- Git

### 2. Clone Repository
```bash
git clone https://github.com/SpeedCraftTV/PapyrusLab.git
cd PapyrusLab
```

### 3. Setup Virtual Environment
```bash
# Create virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate        # macOS/Linux
# or
.venv\Scripts\activate           # Windows
```

### 4. Install Dependencies
```bash
# Install with development tools
pip install -e ".[dev]"

# Or minimal installation
pip install -e .
```

## Running the Application

### Method 1: Python Module
```bash
python -m papyruslab
```

### Method 2: Installed Command
```bash
papyruslab
```

## Running Tests

### All Tests
```bash
pytest
```

### Specific Test File
```bash
pytest tests/unit/test_image_handler.py -v
```

### With Coverage Report
```bash
pytest --cov=papyruslab
```

### Specific Test Category
```bash
pytest tests/unit/                    # Unit tests only
pytest tests/integration/             # Integration tests only
pytest -k "image"                     # Tests matching pattern
```

## Code Quality

### Format Code
```bash
black .
```

### Lint Code
```bash
ruff check .
ruff check . --fix                   # Auto-fix issues
```

### Type Checking
```bash
mypy papyruslab
```

### Run All Quality Checks
```bash
black .
ruff check . --fix
mypy papyruslab
pytest
```

## Project Structure

```
PapyrusLab/
├── papyruslab/              # Main package
│   ├── core/               # Scientific logic
│   │   ├── image_handler.py
│   │   └── data_manager.py
│   ├── ui/                 # User interface
│   │   ├── main_window.py
│   │   ├── widgets/
│   │   └── styles/
│   ├── i18n/               # Translations
│   └── main.py             # Entry point
├── tests/                  # Test suite
│   ├── unit/              # Unit tests
│   ├── integration/       # Integration tests
│   └── data/              # Test fixtures
├── pyproject.toml         # Project config
└── README.md              # Documentation
```

## Common Tasks

### Add a New Image Format
1. Update `SUPPORTED_FORMATS` in `papyruslab/core/constants.py`
2. Test with existing `ImageHandler.load_image()` method
3. Add tests in `tests/unit/test_image_handler.py`

### Add a New Translation String
1. Add to `papyruslab/i18n/en.py` and `papyruslab/i18n/fr.py`
2. Use in UI: `self.translator._("key_name")`
3. Test with `Translator.translate()`

### Add a Processing Filter
1. Create method in `ProcessingPanel` widget
2. Connect to signal in `MainWindow`
3. Add tests for image processing logic

## Troubleshooting

### ImportError: No module named 'PySide6'
```bash
pip install "PySide6>=6.6.0"
```

### Application won't start
1. Check Python version: `python --version` (must be 3.12+)
2. Verify venv activation
3. Reinstall: `pip install -e ".[dev]"`

### TIFF files not loading
```bash
pip install --upgrade pillow opencv-python
```

### Tests fail
```bash
# Clean cache
pytest --cache-clear

# Verbose output
pytest -vv --tb=long
```

## Development Tips

### Hot Reload During Development
```bash
# Terminal 1: Watch tests
pytest-watch tests/

# Terminal 2: Run application
python -m papyruslab
```

### Debug Image Processing
```python
from papyruslab.core.image_handler import ImageHandler
handler = ImageHandler()
handler.load_image("path/to/image.tif")
info = handler.get_image_info()
print(info)
```

### Check Log Output
Logs are saved to: `~/.papyruslab/logs/papyruslab.log`

## Next Steps

- Read the [README.md](README.md) for feature overview
- Check [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines
- Explore test files for code examples
- Review [GitHub Issues](https://github.com/SpeedCraftTV/PapyrusLab/issues) for tasks

## Getting Help

- 📖 Check documentation in `/docs`
- 🐛 Search [existing issues](https://github.com/SpeedCraftTV/PapyrusLab/issues)
- 💬 Ask on [GitHub Discussions](https://github.com/SpeedCraftTV/PapyrusLab/discussions)

---

**Happy coding!** 🎉
