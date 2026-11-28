# PapyrusLab

**Digital Papyrus Research Studio** — An open-source research application for visualizing ancient papyri, with analysis and digital restoration planned.

![PapyrusLab](https://img.shields.io/badge/status-alpha-orange) ![Python](https://img.shields.io/badge/Python-3.12%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

## Overview

**PapyrusLab v0.1.1 is experimental Alpha software**, not production-ready.

PapyrusLab is intended for researchers working with ancient papyri. It is inspired by the Vesuvius Challenge but has **no official affiliation** with it.

### Key Features

- 🖼️ **Multi-format Image Support**: PNG, JPEG, TIFF (including 16-bit depth preservation)
- 🔍 **Visualization**: Interactive zoom, pan and fit to window
- 🔬 **Processing controls**: Interface placeholders; image processing and restoration are not yet implemented
- 🌍 **Bilingual Interface**: English and French language support
- 🏗️ **Modular Architecture**: Easily extensible for new restoration techniques
- 📊 **Data Preservation**: Maintains original digital depth and scientific integrity
- 🎨 **Professional UI**: Dark theme optimized for detailed work
- 🧪 **Automated Testing**: Comprehensive test suite for reliability

## System Requirements

- **Python**: 3.15.2 used for the current validation; `pyproject.toml` declares Python >=3.12. Other versions have not been verified here.
- **OS**:
  - ✅ **macOS Apple Silicon (MacBook Air M5)** — manually validated, including a 2048 × 2048 uint16 TIFF
  - 🚧 **Windows and Linux** — target platforms, not yet validated

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/SpeedCraftTV/PapyrusLab.git
cd PapyrusLab
```

### 2. Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -e ".[dev]"
```

For testing only:
```bash
pip install -e ".[test]"
```

## Quick Start

### Launch the Application

```bash
python -m papyruslab
```

Or using the installed command:
```bash
papyruslab
```

### Run Tests

```bash
pytest
pytest --cov=papyruslab              # With coverage
pytest -v                            # Verbose
pytest tests/unit/                   # Unit tests only
```

### Code Quality

```bash
# Format code
black .

# Lint
ruff check .

# Type checking
mypy papyruslab
```

## Project Structure

```
PapyrusLab/
├── papyruslab/
│   ├── __init__.py
│   ├── main.py                      # Entry point
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── main_window.py           # Main application window
│   │   ├── widgets/
│   │   │   ├── __init__.py
│   │   │   ├── image_viewer.py      # Image visualization
│   │   │   ├── file_explorer.py     # File browser
│   │   │   └── processing_panel.py  # Processing controls
│   │   └── styles/
│   │       ├── __init__.py
│   │       └── __init__.py          # Dark theme stylesheet
│   ├── core/
│   │   ├── __init__.py
│   │   ├── image_handler.py         # Image I/O and processing
│   │   ├── data_manager.py          # Data preservation
│   │   └── constants.py             # Application constants
│   └── i18n/
│       ├── __init__.py
│       ├── translator.py            # Translation system
│       ├── en.py                    # English strings
│       └── fr.py                    # French strings
├── tests/                           # Unit and integration tests
├── pyproject.toml                   # Project configuration
├── LICENSE                          # MIT License
├── README.md                        # This file
└── CONTRIBUTING.md                 # Contribution guidelines
```

## Development Workflow

### Creating a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

### Before Committing

1. Run tests: `pytest`
2. Format code: `black .`
3. Lint: `ruff check .`
4. Type check: `mypy papyruslab`

### Commit Message Format

```
[Type] Short description

Longer explanation if needed.

Closes #123
```

Type: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

## Architecture Principles

### Scientific Integrity

- ✅ **Never modify source files** — All processing is non-destructive
- ✅ **Preserve digital depth** — Maintain 16-bit TIFF and format-specific precision
- ✅ **Separate concerns** — Scientific logic independent from UI
- ✅ **Avoid generative AI** — No synthetic ink trace generation

### Code Organization

- **Modular design**: Independent, testable components
- **Clear separation**: UI ↔ Core Logic ↔ Data Management
- **Extensibility**: Modular architecture for future work
- **Future-ready**: Zarr volume exploration is planned for v0.3.0

## Supported Image Formats

| Format | Extensions | Bit Depth | Support |
|--------|-----------|-----------|---------|
| PNG    | .png      | 8, 16    | Import and display |
| JPEG   | .jpg, .jpeg| 8        | Import and display |
| TIFF   | .tif, .tiff| Format-dependent | Import and display; uint16 manually validated |

## Roadmap

| Version | Focus |
|---------|-------|
| v0.1.0 | Foundations |
| v0.1.1 | Scientific Integrity & Stability |
| v0.2.0 | Image Processing |
| v0.3.0 | Volume Explorer (Zarr) |
| v0.4.0 | Research Workspace |
| v0.5.0 | Ink Analysis |
| v0.6.0 | Experiment Manager |
| v1.0.0 | Stable Release |

Planned for v0.2.0: brightness, contrast, gamma correction, histograms, CLAHE,
inversion, before/after comparison, reset, processing history and export of
processed images, while preserving the original data. These are not available
in v0.1.1.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

### Code of Conduct

Please be respectful and constructive in all interactions.

## Documentation

See [QUICKSTART.md](QUICKSTART.md) and [LIMITATIONS.md](LIMITATIONS.md).

## Troubleshooting

### ImportError: No module named 'PySide6'

```bash
pip install "PySide6>=6.6.0"
```

### Application won't start

1. Verify Python version: `python --version` (should be 3.12+)
2. Check virtual environment: `source .venv/bin/activate`
3. Reinstall dependencies: `pip install -e ".[dev]"`

### TIFF files not loading

Ensure PIL/Pillow is properly installed:
```bash
pip install --upgrade Pillow
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Citation

If you use PapyrusLab in your research, please cite:

```bibtex
@software{papyruslab2026,
  author = {PapyrusLab Contributors},
  title = {PapyrusLab: Digital Papyrus Research Studio},
  year = {2026},
  url = {https://github.com/SpeedCraftTV/PapyrusLab}
}
```

## Acknowledgments

- 🏛️ Inspired by the **Vesuvius Challenge** initiative
- 🤝 Built with modern Python scientific stack (NumPy, OpenCV, PIL)
- 🎨 UI powered by PySide6/Qt6
- 📊 Data management inspired by scientific computing best practices

## Contact & Support

- 🐛 **Report Issues**: [GitHub Issues](https://github.com/SpeedCraftTV/PapyrusLab/issues)
- 💬 **Discussions**: [GitHub Discussions](https://github.com/SpeedCraftTV/PapyrusLab/discussions)
- 📋 **Known Limitations**: See [LIMITATIONS.md](./LIMITATIONS.md)

---

**Made with ❤️ for scientific research and digital preservation**
