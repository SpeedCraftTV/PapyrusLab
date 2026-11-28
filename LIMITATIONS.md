# PapyrusLab v0.1.1 - Known Limitations

PapyrusLab v0.1.1 is experimental Alpha software and is not production-ready.
It has no official affiliation with the Vesuvius Challenge.

## Validation and platforms

The project owner manually validated the application on macOS Apple Silicon
(MacBook Air M5), including PNG and JPEG import, navigation, English/French
switching, and import and display of a 2048 × 2048 uint16 TIFF. This is a
tested example, not a maximum image size. macOS Intel, Windows and Linux have
not been manually validated. Python 3.15.2 was used for validation;
`pyproject.toml` declares Python >=3.12, without establishing that every
version and platform has been tested.

## Current limitations

- The processing panel contains controls, but image processing and digital
  restoration are not implemented. Reset affects the controls.
- Processed image export, Zarr volumes and ink analysis are not implemented.
- Large images may consume substantial memory; no size limit or performance
  guarantee has been established.
- Zoom is limited to 0.1x–5.0x. Float16 and hyperspectral data are not
  explicitly supported.
- Original scientific data and the normalized display representation are
  separate; the application does not modify the source image file.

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

The planned v0.2.0 scope includes brightness, contrast, gamma correction,
histograms, CLAHE, inversion, before/after comparison, reset, processing
history, and export of processed images, with original data preserved. These
features are not implemented in v0.1.1.

Please report bugs and platform-specific issues via
[GitHub Issues](https://github.com/SpeedCraftTV/PapyrusLab/issues).
