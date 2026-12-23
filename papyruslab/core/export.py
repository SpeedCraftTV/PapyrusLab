"""Scientific, non-destructive image export independent from Qt."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from papyruslab.core.constants import APP_VERSION

logger = logging.getLogger(__name__)


class ScientificExportError(Exception):
    """Base error for scientific export failures."""


class UnsupportedExportError(ScientificExportError, ValueError):
    """Raised when a format cannot preserve the supplied scientific array."""


class ExportFileError(ScientificExportError, OSError):
    """Raised when an export file cannot be safely written."""


@dataclass(frozen=True)
class ExportContext:
    """Scientific context copied into an export metadata sidecar."""

    source_filename: str | None = None
    source_sha256: str | None = None
    original_dimensions: tuple[int, ...] = ()
    original_dtype: str | None = None
    non_finite_policy: str = "preserve"
    active_history_step: int = 0
    exported_history_step: int | None = None
    operations_applied: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    operations_redo: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    source_kind: str = "processed"


@dataclass(frozen=True)
class ExportResult:
    """Paths and hashes produced by a successful export."""

    image_path: Path
    metadata_path: Path | None
    image_sha256: str


class ScientificExporter:
    """Write native scientific arrays without display normalization."""

    FORMAT_TIFF = "tiff"
    FORMAT_PNG = "png"
    FORMAT_NPY = "npy"

    @classmethod
    def compatible_formats(cls, array: np.ndarray) -> tuple[str, ...]:
        """Return formats that preserve the supplied array in this environment."""
        cls._validate_array(array)
        formats = [cls.FORMAT_NPY]
        if array.dtype == np.dtype(np.uint8):
            if array.ndim == 2 or (array.ndim == 3 and array.shape[2] in (3, 4)):
                formats.extend((cls.FORMAT_TIFF, cls.FORMAT_PNG))
        elif array.dtype == np.dtype(np.uint16) and array.ndim == 2:
            formats.extend((cls.FORMAT_TIFF, cls.FORMAT_PNG))
        elif array.dtype == np.dtype(np.float32) and array.ndim == 2:
            formats.append(cls.FORMAT_TIFF)
        return tuple(formats)

    @classmethod
    def normalize_destination(cls, destination: str | Path, export_format: str) -> Path:
        """Validate a destination extension and add it when absent."""
        destination_text = str(destination).strip()
        if not destination_text:
            raise ExportFileError("Export destination must not be empty")
        if destination_text.endswith(("/", os.sep)):
            raise ExportFileError("Export destination must name a file")
        normalized_format = export_format.lower().lstrip(".")
        if normalized_format not in {cls.FORMAT_TIFF, cls.FORMAT_PNG, cls.FORMAT_NPY}:
            raise UnsupportedExportError(f"Unsupported export format: {export_format}")
        destination_path = Path(destination_text)
        try:
            if destination_path.name in {"", ".", ".."}:
                raise ExportFileError("Export destination must name a file")
            if destination_path.exists() and destination_path.is_dir():
                raise ExportFileError("Export destination must not be a directory")
        except (OSError, RuntimeError) as exc:
            raise ExportFileError("Cannot safely validate export destination") from exc
        return cls._normalize_extension(destination_path, normalized_format)

    def export(
        self,
        array: np.ndarray,
        destination: str | Path,
        export_format: str,
        *,
        context: ExportContext | None = None,
        source_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        include_metadata: bool = True,
        overwrite: bool = False,
        remove_stale_metadata: bool = False,
    ) -> ExportResult:
        """Export one scientific array and an optional JSON sidecar atomically."""
        self._validate_array(array)
        normalized_format = export_format.lower().lstrip(".")
        if normalized_format not in self.compatible_formats(array):
            raise UnsupportedExportError(
                f"Format '{normalized_format}' cannot preserve {array.dtype} {array.shape}"
            )
        raw_destination = Path(str(destination).strip())
        if source_path is not None and self._paths_equivalent(raw_destination, Path(source_path)):
            raise ExportFileError("Refusing to overwrite the source file")
        destination_path = self.normalize_destination(destination, normalized_format)
        self._validate_destination(
            destination_path,
            source_path=source_path,
            overwrite=overwrite,
        )

        sidecar_path = None
        stale_sidecar_path = destination_path.with_suffix(destination_path.suffix + ".json")
        if include_metadata:
            metadata_text = (
                str(metadata_path).strip() if metadata_path is not None else str(stale_sidecar_path)
            )
            if not metadata_text:
                raise ExportFileError("Metadata destination must not be empty")
            sidecar_path = Path(metadata_text)
            if self._paths_equivalent(sidecar_path, destination_path):
                raise ExportFileError("Metadata path must differ from image path")
            self._validate_destination(
                sidecar_path,
                source_path=source_path,
                overwrite=overwrite,
            )
        elif stale_sidecar_path.exists():
            self._validate_destination(
                stale_sidecar_path,
                source_path=source_path,
                overwrite=True,
            )
            if not remove_stale_metadata:
                raise ExportFileError(
                    "Removing an existing metadata sidecar requires explicit authorization"
                )

        try:
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            if sidecar_path is not None:
                sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ExportFileError("Cannot create export destination directory") from exc

        temporary_paths: list[Path] = []
        backup_paths: dict[Path, Path] = {}
        replaced_paths: list[Path] = []
        cleanup_errors: list[str] = []
        unrecovered_backups: set[Path] = set()
        try:
            image_temp = self._temporary_path(destination_path)
            temporary_paths.append(image_temp)
            self._write_array(image_temp, array, normalized_format)
            image_sha256 = self._sha256(image_temp)

            metadata_temp = None
            if sidecar_path is not None:
                metadata_temp = self._temporary_path(sidecar_path)
                temporary_paths.append(metadata_temp)
                payload = self._metadata(
                    array,
                    normalized_format,
                    image_sha256,
                    context or ExportContext(),
                )
                self._write_json(metadata_temp, payload)

            paths_to_replace = [destination_path]
            if sidecar_path is not None:
                paths_to_replace.append(sidecar_path)
            elif remove_stale_metadata and stale_sidecar_path.exists():
                paths_to_replace.append(stale_sidecar_path)
            for path in paths_to_replace:
                if path.exists():
                    path_authorized = overwrite or (
                        path == stale_sidecar_path and remove_stale_metadata
                    )
                    if not path_authorized:
                        raise ExportFileError(f"Destination already exists: {path}")
                    backup = self._temporary_path(path)
                    os.replace(path, backup)
                    backup_paths[path] = backup

            os.replace(image_temp, destination_path)
            temporary_paths.remove(image_temp)
            replaced_paths.append(destination_path)
            if metadata_temp is not None and sidecar_path is not None:
                os.replace(metadata_temp, sidecar_path)
                temporary_paths.remove(metadata_temp)
                replaced_paths.append(sidecar_path)
            elif stale_sidecar_path in backup_paths:
                replaced_paths.append(stale_sidecar_path)
        except (ScientificExportError, OSError, ValueError) as exc:
            restoration_error, unrecovered_backups = self._restore_after_failure(
                destination_path,
                sidecar_path,
                stale_sidecar_path,
                backup_paths,
                replaced_paths,
            )
            if restoration_error is not None:
                logger.exception("Scientific export failed and restoration also failed")
                recovery_locations = ", ".join(str(path) for path in unrecovered_backups)
                raise ExportFileError(
                    f"Scientific export failed: {exc}; restoration failed: "
                    f"{restoration_error}; recovery files: {recovery_locations}"
                ) from exc
            raise ExportFileError(f"Scientific export failed: {exc}") from exc
        finally:
            for temporary in temporary_paths:
                error = self._unlink_quietly(temporary)
                if error is not None:
                    cleanup_errors.append(error)
            for backup in backup_paths.values():
                if backup in unrecovered_backups:
                    logger.error("Preserving recovery backup: %s", backup)
                    continue
                error = self._unlink_quietly(backup)
                if error is not None:
                    cleanup_errors.append(error)

        if cleanup_errors:
            raise ExportFileError(
                "Scientific export completed but temporary cleanup failed: "
                + "; ".join(cleanup_errors)
            )
        return ExportResult(destination_path, sidecar_path, image_sha256)

    @classmethod
    def _normalize_extension(cls, destination: Path, export_format: str) -> Path:
        expected = {
            cls.FORMAT_TIFF: {".tif", ".tiff"},
            cls.FORMAT_PNG: {".png"},
            cls.FORMAT_NPY: {".npy"},
        }[export_format]
        if not destination.suffix:
            return destination.with_name(destination.name + f".{export_format}")
        if destination.suffix.lower() not in expected:
            raise UnsupportedExportError(
                f"Extension '{destination.suffix}' is incompatible with {export_format}"
            )
        return destination

    @staticmethod
    def _paths_equivalent(first: Path, second: Path) -> bool:
        try:
            if first.exists() and second.exists() and os.path.samefile(first, second):
                return True
            return first.resolve(strict=False) == second.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ExportFileError(f"Cannot safely resolve export path: {first}") from exc

    @staticmethod
    def _unlink_quietly(path: Path) -> str | None:
        try:
            path.unlink(missing_ok=True)
            return None
        except OSError:
            logger.warning("Could not clean temporary export file: %s", path, exc_info=True)
            return str(path)

    @classmethod
    def _restore_after_failure(
        cls,
        destination_path: Path,
        sidecar_path: Path | None,
        stale_sidecar_path: Path,
        backup_paths: dict[Path, Path],
        replaced_paths: list[Path],
    ) -> tuple[str | None, set[Path]]:
        errors: list[str] = []
        unrecovered_backups: set[Path] = set()
        for path in reversed(replaced_paths):
            try:
                if path.exists():
                    path.unlink()
            except OSError as exc:
                errors.append(f"remove {path}: {exc}")
        paths = [destination_path]
        if sidecar_path is not None:
            paths.append(sidecar_path)
        elif stale_sidecar_path in backup_paths:
            paths.append(stale_sidecar_path)
        for path in paths:
            backup = backup_paths.get(path)
            if backup is not None and backup.exists():
                try:
                    os.replace(backup, path)
                except OSError as exc:
                    errors.append(f"restore {path}: {exc}")
                    unrecovered_backups.add(backup)
        return (("; ".join(errors) if errors else None), unrecovered_backups)

    @staticmethod
    def _validate_array(array: np.ndarray) -> None:
        if not isinstance(array, np.ndarray) or array.size == 0:
            raise UnsupportedExportError("Export requires a non-empty NumPy array")
        if array.ndim not in (2, 3):
            raise UnsupportedExportError("Export supports only 2D or 3D arrays")
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
            array.dtype, np.complexfloating
        ):
            raise UnsupportedExportError(f"Unsupported scientific dtype: {array.dtype}")
        if array.ndim == 3 and array.shape[2] not in (3, 4):
            raise UnsupportedExportError("3D arrays must have 3 or 4 channels")

    @staticmethod
    def _validate_destination(
        destination: Path,
        *,
        source_path: str | Path | None,
        overwrite: bool,
    ) -> None:
        try:
            if source_path is not None:
                source = Path(source_path)
                if destination.exists() and os.path.samefile(destination, source):
                    raise ExportFileError("Refusing to overwrite the source file")
                if destination.resolve(strict=False) == source.resolve(strict=False):
                    raise ExportFileError("Refusing to overwrite the source file")
            if destination.exists() and not overwrite:
                raise ExportFileError(f"Destination already exists: {destination}")
            if destination.exists() and destination.is_dir():
                raise ExportFileError(f"Destination is a directory: {destination}")
        except (OSError, RuntimeError) as exc:
            raise ExportFileError(
                f"Cannot safely validate export destination: {destination}"
            ) from exc

    @staticmethod
    def _temporary_path(destination: Path) -> Path:
        return destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")

    @classmethod
    def _write_array(cls, path: Path, array: np.ndarray, export_format: str) -> None:
        try:
            if export_format == cls.FORMAT_NPY:
                with path.open("wb") as stream:
                    np.save(stream, array, allow_pickle=False)
            else:
                image = Image.fromarray(np.ascontiguousarray(array))
                image.save(path, format="TIFF" if export_format == cls.FORMAT_TIFF else "PNG")
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        except (OSError, ValueError, TypeError) as exc:
            raise ExportFileError(f"Cannot write {export_format} data") from exc

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        try:
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        except (OSError, TypeError, ValueError) as exc:
            raise ExportFileError("Cannot write export metadata") from exc

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _metadata(
        array: np.ndarray,
        export_format: str,
        image_sha256: str,
        context: ExportContext,
    ) -> dict[str, Any]:
        source_filename = Path(context.source_filename).name if context.source_filename else None
        applied = [] if context.source_kind == "original" else list(context.operations_applied)
        return {
            "schema_version": "1.0",
            "papyruslab_version": APP_VERSION,
            "export_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_filename": source_filename,
            "source_sha256": context.source_sha256,
            "exported_file_sha256": image_sha256,
            "original_dimensions": list(context.original_dimensions),
            "exported_dimensions": list(array.shape),
            "original_dtype": context.original_dtype,
            "exported_dtype": str(array.dtype),
            "export_format": export_format,
            "non_finite_policy": context.non_finite_policy,
            "active_history_step": context.active_history_step,
            "exported_history_step": (
                0
                if context.source_kind == "original"
                else (
                    context.active_history_step
                    if context.exported_history_step is None
                    else context.exported_history_step
                )
            ),
            "export_source": context.source_kind,
            "operations_applied": applied,
            "operations_available_redo": list(context.operations_redo),
            "source_active_operations": list(context.operations_applied),
            "library_versions": {
                "numpy": np.__version__,
                "pillow": Image.__version__,
                "opencv": cv2.__version__,
            },
        }
