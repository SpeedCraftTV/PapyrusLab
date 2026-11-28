"""Non-destructive, UI-independent image processing primitives.

This module intentionally provides the processing architecture, not concrete
image filters. Operations receive a private working copy and must return a
numeric two- or three-dimensional NumPy array. Dtype changes are rejected by
default so that scientific data is not silently converted.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Callable, Iterable

import numpy as np


class ProcessingError(Exception):
    """Base class for processing errors."""


class InvalidImageError(ProcessingError, ValueError):
    """Raised when an image array does not satisfy the engine contract."""


class InvalidOperationError(ProcessingError, ValueError):
    """Raised when an operation or its parameters are invalid."""


class OperationExecutionError(ProcessingError, RuntimeError):
    """Raised when an operation cannot produce a valid result."""


def _freeze_json_value(value: Any, path: str) -> Any:
    """Freeze a strict JSON value and reject ambiguous Python conversions."""
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise InvalidOperationError(f"Parameter key at {path} must be a string")
            frozen[key] = _freeze_json_value(child, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, list):
        return tuple(
            _freeze_json_value(child, f"{path}[{index}]") for index, child in enumerate(value)
        )
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise InvalidOperationError(f"Parameter at {path} must be finite")
        return value
    raise InvalidOperationError(f"Parameter at {path} is not a strict JSON value")


def _thaw_json_value(value: Any) -> Any:
    """Return an independent mutable representation of a frozen JSON value."""
    if isinstance(value, Mapping):
        return {key: _thaw_json_value(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(child) for child in value]
    return value


def _validate_image_array(image: np.ndarray, *, allow_non_finite: bool = True) -> None:
    """Validate the array contract shared by originals and operation results."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError("Image must be a NumPy array")
    if image.size == 0:
        raise InvalidImageError("Image array must not be empty")
    if image.ndim not in (2, 3):
        raise InvalidImageError(f"Image must be 2D or 3D, got {image.ndim}D")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(image.dtype, np.complexfloating):
        raise InvalidImageError(f"Unsupported image dtype: {image.dtype}")
    if not allow_non_finite and np.issubdtype(image.dtype, np.inexact):
        if not np.isfinite(image).all():
            raise InvalidImageError("Image contains NaN or Inf values")


@dataclass(frozen=True)
class OperationSpec:
    """Serializable description of an operation and its parameters."""

    name: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidOperationError("Operation name must be a non-empty string")
        if not isinstance(self.parameters, Mapping):
            raise InvalidOperationError("Operation parameters must be a JSON object")
        object.__setattr__(
            self,
            "parameters",
            _freeze_json_value(self.parameters, "parameters"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-compatible representation."""
        return {"name": self.name, "parameters": _thaw_json_value(self.parameters)}

    def to_json(self) -> str:
        """Serialize this operation specification as JSON."""
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True)


class ProcessingOperation(ABC):
    """Common interface for deterministic image processing operations.

    Implementations are responsible for choosing safe intermediate dtypes,
    rounding rules, and saturation or rejection behavior for out-of-range
    results. The generic pipeline can validate the returned array, but cannot
    detect overflow that occurred inside an arbitrary callable.
    """

    preserve_dtype = True

    @property
    @abstractmethod
    def spec(self) -> OperationSpec:
        """Return the serializable operation description."""

    def validate_input(self, image: np.ndarray) -> None:
        """Validate an input before execution."""
        _validate_image_array(image)

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """Return the processed image without modifying the source image."""


class CallableOperation(ProcessingOperation):
    """Adapt a deterministic callable to the processing operation interface.

    The callable is deliberately kept separate from :class:`OperationSpec`;
    only the name and JSON parameters are serialized.
    """

    def __init__(
        self,
        name: str,
        function: Callable[[np.ndarray], np.ndarray],
        parameters: Mapping[str, Any] | None = None,
        *,
        preserve_dtype: bool = True,
        parameter_validator: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._spec = OperationSpec(name, {} if parameters is None else parameters)
        if not callable(function):
            raise InvalidOperationError("Operation function must be callable")
        self._function = function
        self.preserve_dtype = preserve_dtype
        if parameter_validator is not None:
            parameter_validator(self._spec.parameters)

    @property
    def spec(self) -> OperationSpec:
        """Return this operation's serializable specification."""
        return self._spec

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Execute the wrapped callable."""
        return self._function(image)


@dataclass(frozen=True)
class OperationRecord:
    """One successfully committed operation in a pipeline history."""

    order: int
    spec: OperationSpec
    input_dtype: str
    output_dtype: str
    dtype_policy: str
    operation_id: str = ""
    timestamp_utc: str = ""
    input_shape: tuple[int, ...] = ()
    output_shape: tuple[int, ...] = ()
    non_finite_policy: str = "preserve"
    source_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the legacy serializable history entry."""
        return {
            "order": self.order,
            "input_dtype": self.input_dtype,
            "output_dtype": self.output_dtype,
            "dtype_policy": self.dtype_policy,
            **self.spec.to_dict(),
        }

    def to_scientific_dict(self) -> dict[str, Any]:
        """Return the complete immutable scientific history entry."""
        return {
            "order": self.order,
            "operation": self.operation_id or self.spec.name,
            "operation_id": self.operation_id or self.spec.name,
            "timestamp_utc": self.timestamp_utc,
            "input_dtype": self.input_dtype,
            "output_dtype": self.output_dtype,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "dtype_policy": self.dtype_policy,
            "non_finite_policy": self.non_finite_policy,
            "source_sha256": self.source_sha256,
            **self.spec.to_dict(),
        }


class ProcessingPipeline:
    """Apply deterministic, non-destructive operations to an image.

    The original array is copied at construction and stored read-only. The
    current result is a separate array. Each operation runs on a private copy,
    and state is committed only after the result passes validation. The
    default ``preserve`` policy keeps NaN and Inf untouched unless an
    operation explicitly changes them.
    """

    def __init__(
        self,
        original: np.ndarray,
        *,
        non_finite_policy: str = "preserve",
        source_sha256: str | None = None,
    ) -> None:
        if non_finite_policy not in {"preserve", "reject"}:
            raise InvalidOperationError("non_finite_policy must be either 'preserve' or 'reject'")
        _validate_image_array(original, allow_non_finite=non_finite_policy == "preserve")
        self._non_finite_policy = non_finite_policy
        if source_sha256 is not None and (not isinstance(source_sha256, str) or not source_sha256):
            raise InvalidOperationError("source_sha256 must be a non-empty string or None")
        self._source_sha256 = source_sha256
        self._original = np.array(original, copy=True, order="K")
        self._original.setflags(write=False)
        self._current = np.array(original, copy=True, order="K")
        self._operations: list[ProcessingOperation] = []
        self._history: list[OperationRecord] = []
        self._cursor = 0

    @property
    def non_finite_policy(self) -> str:
        """Return the configured NaN/Inf policy."""
        return self._non_finite_policy

    @property
    def source_sha256(self) -> str | None:
        """Return the source identity supplied for this pipeline."""
        return self._source_sha256

    @property
    def active_step(self) -> int:
        """Return the active step, where zero is the original image."""
        return self._cursor

    @property
    def total_steps(self) -> int:
        """Return the number of operations in the current branch."""
        return len(self._operations)

    @property
    def original(self) -> np.ndarray:
        """Return an independent copy of the protected original data."""
        return np.array(self._original, copy=True, order="K")

    @property
    def current(self) -> np.ndarray:
        """Return an independent copy of the current processed data."""
        return np.array(self._current, copy=True, order="K")

    @property
    def history(self) -> tuple[OperationRecord, ...]:
        """Return immutable records up to the active step."""
        return tuple(self._history[: self._cursor])

    @property
    def redo_history(self) -> tuple[OperationRecord, ...]:
        """Return immutable records available for redo."""
        return tuple(self._history[self._cursor :])

    @property
    def timeline(self) -> tuple[OperationRecord, ...]:
        """Return the active branch, including records available for redo."""
        return tuple(self._history)

    def can_undo(self) -> bool:
        """Return whether an earlier step is available."""
        return self._cursor > 0

    def can_redo(self) -> bool:
        """Return whether a later step is available."""
        return self._cursor < len(self._operations)

    def apply(self, operation: ProcessingOperation) -> np.ndarray:
        """Apply one operation atomically and return the new current result."""
        return self.apply_many([operation])

    def apply_many(self, operations: Iterable[ProcessingOperation]) -> np.ndarray:
        """Apply operations in order, committing only if all operations succeed."""
        operations_list = list(operations)
        operation_specs: list[OperationSpec] = []
        for operation in operations_list:
            if not isinstance(operation, ProcessingOperation):
                raise InvalidOperationError("All operations must be ProcessingOperation instances")
            try:
                spec = operation.spec
            except Exception as exc:
                raise InvalidOperationError("Operation spec could not be read") from exc
            if not isinstance(spec, OperationSpec):
                raise InvalidOperationError("Operation spec must be an OperationSpec")
            operation_specs.append(spec)

        working = np.array(self._current, copy=True, order="K")
        new_records: list[OperationRecord] = []
        for operation, spec in zip(operations_list, operation_specs, strict=True):
            input_dtype = str(working.dtype)
            input_shape = tuple(working.shape)
            working = self._execute(operation, spec, working)
            new_records.append(
                OperationRecord(
                    self._cursor + len(new_records) + 1,
                    spec,
                    input_dtype,
                    str(working.dtype),
                    "preserve" if operation.preserve_dtype else "explicit",
                    operation_id=spec.name,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    input_shape=input_shape,
                    output_shape=tuple(working.shape),
                    non_finite_policy=self._non_finite_policy,
                    source_sha256=self._source_sha256,
                )
            )

        branch_operations = self._operations[: self._cursor]
        branch_history = self._history[: self._cursor]
        self._operations = branch_operations + operations_list
        self._history = branch_history + new_records
        self._cursor += len(new_records)
        self._current = working
        return self.current

    def reset(self) -> np.ndarray:
        """Restore the original data and clear the active and redo branches."""
        self._current = np.array(self._original, copy=True, order="K")
        self._operations.clear()
        self._history.clear()
        self._cursor = 0
        return self.current

    def undo(self) -> np.ndarray:
        """Move one step backward and reconstruct the selected result."""
        if not self.can_undo():
            raise InvalidOperationError("No operation is available to undo")
        return self.checkout(self._cursor - 1)

    def redo(self) -> np.ndarray:
        """Move one step forward and reconstruct the selected result."""
        if not self.can_redo():
            raise InvalidOperationError("No operation is available to redo")
        return self.checkout(self._cursor + 1)

    def checkout(self, step: int) -> np.ndarray:
        """Reconstruct and activate a step in the current operation branch."""
        if type(step) is not int or step < 0 or step > len(self._operations):
            raise InvalidOperationError("History step is outside the available range")
        if step == self._cursor:
            return self.current
        reconstructed = self._reconstruct(step)
        self._current = reconstructed
        self._cursor = step
        return self.current

    def history_as_dict(self) -> list[dict[str, Any]]:
        """Return a serializable copy of the operation history."""
        return [record.to_dict() for record in self._history]

    def history_as_json(self) -> str:
        """Serialize the operation history as deterministic JSON."""
        return json.dumps(self.history_as_dict(), allow_nan=False, sort_keys=True)

    def scientific_history_as_dict(self) -> dict[str, Any]:
        """Return complete active-branch and redo metadata."""
        return {
            "source_sha256": self._source_sha256,
            "original_dtype": str(self._original.dtype),
            "original_shape": list(self._original.shape),
            "non_finite_policy": self._non_finite_policy,
            "active_step": self._cursor,
            "operations": [record.to_scientific_dict() for record in self._history],
        }

    def scientific_history_as_json(self) -> str:
        """Serialize complete scientific history deterministically."""
        return json.dumps(self.scientific_history_as_dict(), allow_nan=False, sort_keys=True)

    def _reconstruct(self, step: int) -> np.ndarray:
        """Rebuild a step from the protected original without committing state."""
        working = np.array(self._original, copy=True, order="K")
        for operation, record in zip(
            self._operations[:step],
            self._history[:step],
            strict=True,
        ):
            working = self._execute(operation, record.spec, working)
        return working

    def _execute(
        self,
        operation: ProcessingOperation,
        spec: OperationSpec,
        image: np.ndarray,
    ) -> np.ndarray:
        if self._non_finite_policy == "reject":
            _validate_image_array(image, allow_non_finite=False)

        input_shape = image.shape
        input_dtype = image.dtype
        validation_input = np.array(image, copy=True, order="K")
        try:
            operation.validate_input(validation_input)
        except ProcessingError:
            raise
        except Exception as exc:
            raise OperationExecutionError(
                f"Operation '{spec.name}' failed during validation"
            ) from exc

        private_input = np.array(image, copy=True, order="K")
        try:
            result = operation.apply(private_input)
        except ProcessingError:
            raise
        except Exception as exc:
            raise OperationExecutionError(
                f"Operation '{spec.name}' failed during execution"
            ) from exc

        try:
            _validate_image_array(
                result,
                allow_non_finite=self._non_finite_policy == "preserve",
            )
        except InvalidImageError as exc:
            raise OperationExecutionError(
                f"Operation '{spec.name}' returned an invalid image"
            ) from exc

        if result.shape != input_shape:
            raise OperationExecutionError(
                f"Operation '{spec.name}' changed shape from " f"{input_shape} to {result.shape}"
            )
        if operation.preserve_dtype and result.dtype != input_dtype:
            raise OperationExecutionError(
                f"Operation '{spec.name}' changed dtype from "
                f"{input_dtype} to {result.dtype} without an explicit dtype policy"
            )
        return np.array(result, copy=True, order="K")
