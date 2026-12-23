"""Tests for native scientific image export."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from papyruslab.core.export import (
    ExportContext,
    ExportFileError,
    ScientificExporter,
    UnsupportedExportError,
)


def test_npy_round_trip_preserves_float_values_and_non_finite_data(tmp_path):
    source = np.array([[0.5, np.nan], [np.inf, -np.inf]], dtype=np.float64)
    destination = tmp_path / "result.npy"

    result = ScientificExporter().export(source, destination, "npy")

    loaded = np.load(result.image_path, allow_pickle=False)
    assert loaded.dtype == source.dtype
    np.testing.assert_array_equal(loaded, source)
    assert result.metadata_path is not None
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["exported_dtype"] == "float64"
    assert metadata["exported_dimensions"] == [2, 2]
    assert metadata["exported_file_sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("dtype", "export_format"),
    [
        (np.uint8, "png"),
        (np.uint16, "png"),
        (np.uint8, "tiff"),
        (np.uint16, "tiff"),
        (np.float32, "tiff"),
    ],
)
def test_supported_raster_formats_round_trip(dtype, export_format, tmp_path):
    source = np.arange(64, dtype=dtype).reshape(8, 8)
    destination = tmp_path / f"result.{export_format}"

    ScientificExporter().export(source, destination, export_format)

    with Image.open(destination) as image:
        loaded = np.asarray(image)
    assert loaded.dtype == source.dtype
    np.testing.assert_array_equal(loaded, source)


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("export_format", ["png", "tiff"])
def test_rgb_and_rgba_uint8_are_exported_without_normalization(channels, export_format, tmp_path):
    source = np.arange(4 * 4 * channels, dtype=np.uint8).reshape(4, 4, channels)
    destination = tmp_path / f"color.{export_format}"

    ScientificExporter().export(source, destination, export_format)

    with Image.open(destination) as image:
        loaded = np.asarray(image)
    assert loaded.shape == source.shape
    np.testing.assert_array_equal(loaded, source)


def test_uint16_raster_values_above_byte_range_are_preserved(tmp_path):
    source = np.array([[0, 255, 256, 4095], [32768, 65535, 1000, 50000]], dtype=np.uint16)
    for export_format in ("png", "tif", "tiff"):
        destination = tmp_path / f"wide.{export_format}"
        ScientificExporter().export(
            source, destination, "tiff" if export_format != "png" else "png"
        )
        with Image.open(destination) as image:
            loaded = np.asarray(image)
        assert loaded.dtype == np.uint16
        np.testing.assert_array_equal(loaded, source)


def test_float32_tiff_preserves_fractional_negative_and_non_finite_values(tmp_path):
    source = np.array([[-1.5, 0.25], [np.nan, np.inf]], dtype=np.float32)
    destination = tmp_path / "float.tiff"

    ScientificExporter().export(source, destination, "tiff")

    with Image.open(destination) as image:
        loaded = np.asarray(image)
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, source)


@pytest.mark.parametrize(
    "source",
    [
        np.arange(12, dtype=np.uint8).reshape(3, 4),
        np.arange(12, dtype=np.uint16).reshape(3, 4),
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.arange(12, dtype=np.float64).reshape(3, 4),
        np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
    ],
)
def test_npy_round_trip_preserves_dtype_shape_and_channel_order(source, tmp_path):
    destination = tmp_path / "array.npy"

    ScientificExporter().export(source, destination, "npy")

    loaded = np.load(destination, allow_pickle=False)
    assert loaded.dtype == source.dtype
    assert loaded.shape == source.shape
    np.testing.assert_array_equal(loaded, source)


def test_incompatible_format_is_rejected_without_writing(tmp_path):
    source = np.arange(16, dtype=np.float64).reshape(4, 4)
    destination = tmp_path / "result.png"

    with pytest.raises(UnsupportedExportError):
        ScientificExporter().export(source, destination, "png")

    assert not destination.exists()


def test_destination_extension_is_validated_or_added(tmp_path):
    exporter = ScientificExporter()
    normalized = exporter.normalize_destination(tmp_path / "result", "tiff")
    assert normalized.name == "result.tiff"
    assert exporter.normalize_destination(tmp_path / "result.tif", "tiff").suffix == ".tif"
    with pytest.raises(UnsupportedExportError):
        exporter.normalize_destination(tmp_path / "result.png", "tiff")
    with pytest.raises(ExportFileError):
        exporter.normalize_destination("   ", "npy")
    with pytest.raises(ExportFileError):
        exporter.normalize_destination(Path(""), "npy")
    with pytest.raises(ExportFileError):
        exporter.normalize_destination(tmp_path, "npy")


def test_export_protects_source_and_preserves_context_metadata(tmp_path):
    source_path = tmp_path / "source.png"
    source_path.write_bytes(b"source")
    destination = tmp_path / "export.npy"
    context = ExportContext(
        source_filename=str(source_path),
        source_sha256="abc",
        original_dimensions=(2, 2),
        original_dtype="uint8",
        active_history_step=1,
        operations_applied=({"operation_id": "invert", "parameters": {}},),
        operations_redo=({"operation_id": "brightness", "parameters": {"delta": 1}},),
    )

    ScientificExporter().export(
        np.ones((2, 2), dtype=np.uint8),
        destination,
        "npy",
        context=context,
        source_path=source_path,
    )

    metadata = json.loads(destination.with_suffix(".npy.json").read_text(encoding="utf-8"))
    assert metadata["operations_applied"][0]["operation_id"] == "invert"
    assert metadata["operations_available_redo"][0]["operation_id"] == "brightness"
    with pytest.raises(ExportFileError):
        ScientificExporter().export(
            np.ones((2, 2), dtype=np.uint8),
            source_path,
            "npy",
            source_path=source_path,
        )


def test_source_protection_covers_hardlink_and_symlink(tmp_path):
    source = tmp_path / "source.npy"
    np.save(source, np.ones((2, 2), dtype=np.uint8), allow_pickle=False)
    hardlink = tmp_path / "hardlink.npy"
    symlink = tmp_path / "symlink.npy"
    hardlink.hardlink_to(source)
    symlink.symlink_to(source)
    exporter = ScientificExporter()

    for destination in (hardlink, symlink):
        with pytest.raises(ExportFileError):
            exporter.export(
                np.zeros((2, 2), dtype=np.uint8),
                destination,
                "npy",
                source_path=source,
                overwrite=True,
            )


def test_metadata_collision_and_stale_sidecar_are_not_silent(tmp_path):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    sidecar.write_text("old", encoding="utf-8")
    exporter = ScientificExporter()

    with pytest.raises(ExportFileError):
        exporter.export(
            np.zeros((2, 2), dtype=np.uint8), destination, "npy", include_metadata=False
        )
    exporter.export(
        np.zeros((2, 2), dtype=np.uint8),
        destination,
        "npy",
        include_metadata=False,
        overwrite=True,
        remove_stale_metadata=True,
    )
    assert not sidecar.exists()

    with pytest.raises(ExportFileError):
        exporter.export(
            np.zeros((2, 2), dtype=np.uint8),
            destination,
            "npy",
            metadata_path=destination,
            overwrite=True,
        )


def test_explicit_stale_sidecar_removal_does_not_authorize_image_overwrite(tmp_path):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    sidecar.write_text("old-json", encoding="utf-8")

    result = ScientificExporter().export(
        np.ones((2, 2), dtype=np.uint8),
        destination,
        "npy",
        include_metadata=False,
        overwrite=False,
        remove_stale_metadata=True,
    )

    assert result.image_path == destination
    assert destination.exists()
    assert not sidecar.exists()


def test_failed_image_write_preserves_existing_files_and_cleans_temps(tmp_path, monkeypatch):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    destination.write_bytes(b"old-image")
    sidecar.write_text("old-json", encoding="utf-8")
    exporter = ScientificExporter()

    def fail_write(*args, **kwargs):
        raise ExportFileError("image failure")

    monkeypatch.setattr(exporter, "_write_array", fail_write)
    with pytest.raises(ExportFileError):
        exporter.export(np.zeros((2, 2), dtype=np.uint8), destination, "npy", overwrite=True)
    assert destination.read_bytes() == b"old-image"
    assert sidecar.read_text(encoding="utf-8") == "old-json"
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_json_write_preserves_existing_files_and_cleans_temps(tmp_path, monkeypatch):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    destination.write_bytes(b"old-image")
    sidecar.write_text("old-json", encoding="utf-8")
    exporter = ScientificExporter()

    def fail_write(*args, **kwargs):
        raise ExportFileError("json failure")

    monkeypatch.setattr(exporter, "_write_json", fail_write)
    with pytest.raises(ExportFileError):
        exporter.export(np.zeros((2, 2), dtype=np.uint8), destination, "npy", overwrite=True)
    assert destination.read_bytes() == b"old-image"
    assert sidecar.read_text(encoding="utf-8") == "old-json"
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_second_replacement_restores_image_and_json(tmp_path, monkeypatch):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    destination.write_bytes(b"old-image")
    sidecar.write_text("old-json", encoding="utf-8")
    exporter = ScientificExporter()
    original_replace = __import__("os").replace
    failed = False

    def fail_second_replace(source, target):
        nonlocal failed
        if target == sidecar and Path(source).name.startswith(".") and not failed:
            failed = True
            raise OSError("second replacement failure")
        original_replace(source, target)

    monkeypatch.setattr("papyruslab.core.export.os.replace", fail_second_replace)
    with pytest.raises(ExportFileError):
        exporter.export(np.zeros((2, 2), dtype=np.uint8), destination, "npy", overwrite=True)
    assert destination.read_bytes() == b"old-image"
    assert sidecar.read_text(encoding="utf-8") == "old-json"
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_first_replacement_restores_existing_files(tmp_path, monkeypatch):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    destination.write_bytes(b"old-image")
    sidecar.write_text("old-json", encoding="utf-8")
    original_replace = __import__("os").replace
    failed = False

    def fail_first_replace(source, target):
        nonlocal failed
        if target == destination and Path(source).name.startswith(".") and not failed:
            failed = True
            raise OSError("first replacement failure")
        original_replace(source, target)

    monkeypatch.setattr("papyruslab.core.export.os.replace", fail_first_replace)
    with pytest.raises(ExportFileError):
        ScientificExporter().export(
            np.zeros((2, 2), dtype=np.uint8),
            destination,
            "npy",
            overwrite=True,
        )
    assert destination.read_bytes() == b"old-image"
    assert sidecar.read_text(encoding="utf-8") == "old-json"
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_restoration_preserves_recovery_backup(tmp_path, monkeypatch):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    destination.write_bytes(b"old-image")
    sidecar.write_text("old-json", encoding="utf-8")
    original_replace = __import__("os").replace
    sidecar_replacements = 0

    def fail_restore(source, target):
        nonlocal sidecar_replacements
        if target == sidecar:
            sidecar_replacements += 1
            if sidecar_replacements <= 2:
                raise OSError("restoration failure")
        original_replace(source, target)

    monkeypatch.setattr("papyruslab.core.export.os.replace", fail_restore)
    with pytest.raises(ExportFileError, match="recovery files") as error:
        ScientificExporter().export(
            np.zeros((2, 2), dtype=np.uint8),
            destination,
            "npy",
            overwrite=True,
        )
    assert destination.read_bytes() == b"old-image"
    recovery_files = list(tmp_path.glob(".*.tmp"))
    assert recovery_files
    assert recovery_files[0].read_text(encoding="utf-8") == "old-json"
    assert str(recovery_files[0]) in str(error.value)


def test_stale_sidecar_cannot_be_removed_if_it_is_the_source(tmp_path):
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    sidecar.write_text("source-json", encoding="utf-8")

    with pytest.raises(ExportFileError):
        ScientificExporter().export(
            np.zeros((2, 2), dtype=np.uint8),
            destination,
            "npy",
            source_path=sidecar,
            include_metadata=False,
            remove_stale_metadata=True,
        )
    assert sidecar.read_text(encoding="utf-8") == "source-json"


def test_original_export_does_not_report_active_operations(tmp_path):
    destination = tmp_path / "original.npy"
    context = ExportContext(
        source_kind="original",
        operations_applied=({"operation_id": "invert"},),
        operations_redo=({"operation_id": "brightness"},),
    )

    ScientificExporter().export(
        np.zeros((2, 2), dtype=np.uint8),
        destination,
        "npy",
        context=context,
    )

    metadata = json.loads(destination.with_suffix(".npy.json").read_text(encoding="utf-8"))
    assert metadata["operations_applied"] == []
    assert metadata["source_active_operations"][0]["operation_id"] == "invert"
    assert metadata["exported_history_step"] == 0
