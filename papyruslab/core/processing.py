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

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable history entry."""
        return {
            "order": self.order,
            "input_dtype": self.input_dtype,
            "output_dtype": self.output_dtype,
            "dtype_policy": self.dtype_policy,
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
    ) -> None:
        if non_finite_policy not in {"preserve", "reject"}:
            raise InvalidOperationError("non_finite_policy must be either 'preserve' or 'reject'")
        _validate_image_array(original, allow_non_finite=non_finite_policy == "preserve")
        self._non_finite_policy = non_finite_policy
        self._original = np.array(original, copy=True, order="K")
        self._original.setflags(write=False)
        self._current = np.array(original, copy=True, order="K")
        self._history: list[OperationRecord] = []

    @property
    def non_finite_policy(self) -> str:
        """Return the configured NaN/Inf policy."""
        return self._non_finite_policy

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
        """Return an immutable view of committed operation records."""
        return tuple(self._history)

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
            working = self._execute(operation, spec, working)
            new_records.append(
                OperationRecord(
                    len(self._history) + len(new_records) + 1,
                    spec,
                    input_dtype,
                    str(working.dtype),
                    "preserve" if operation.preserve_dtype else "explicit",
                )
            )

        self._current = working
        self._history.extend(new_records)
        return self.current

    def reset(self) -> np.ndarray:
        """Restore the current result to the original data and clear history."""
        self._current = np.array(self._original, copy=True, order="K")
        self._history.clear()
        return self.current

    def history_as_dict(self) -> list[dict[str, Any]]:
        """Return a serializable copy of the operation history."""
        return [record.to_dict() for record in self._history]

    def history_as_json(self) -> str:
        """Serialize the operation history as deterministic JSON."""
        return json.dumps(self.history_as_dict(), allow_nan=False, sort_keys=True)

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
