# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.1.1] - Alpha

### Scientific Integrity & Stability

- Scientific image data is kept separate from the normalized display copy;
  source image files are not modified by visualization.
- Image import supports PNG, JPEG and TIFF. Tests exercise preservation of
  uint8, uint16 and float32 data and scientific edge cases.
- Navigation includes auto-fit, zoom, trackpad gestures, and panning with
  middle mouse or Space + left-click.
- English and French interface texts can be switched without restarting.
- The processing panel is a placeholder; image processing and restoration are
  not implemented.
- The project owner manually validated macOS Apple Silicon (MacBook Air M5),
  including a 2048 × 2048 uint16 TIFF. Windows and Linux remain unvalidated.

## [0.1.0] - Foundations

- Initial PySide6 interface, image loading, translation framework, project
  structure and automated tests.

## Planned releases

| Version | Focus |
|---------|-------|
| v0.2.0 | Image Processing |
| v0.3.0 | Volume Explorer (Zarr) |
| v0.4.0 | Research Workspace |
| v0.5.0 | Ink Analysis |
| v0.6.0 | Experiment Manager |
| v1.0.0 | Stable Release |

The v0.2.0 plan covers brightness, contrast, gamma correction, histograms,
CLAHE, inversion, before/after comparison, reset, processing history and
processed-image export while preserving original data.

PapyrusLab is independent and has no official affiliation with the Vesuvius
Challenge. See [LIMITATIONS.md](LIMITATIONS.md) for current limitations and
[README.md](README.md) for setup instructions.
