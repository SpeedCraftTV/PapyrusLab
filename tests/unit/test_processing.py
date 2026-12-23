"""Unit tests for the non-destructive processing engine."""

import json
from datetime import datetime

import numpy as np
import pytest

from papyruslab.core.processing import (
    CallableOperation,
    InvalidImageError,
    InvalidOperationError,
    OperationExecutionError,
    OperationSpec,
    ProcessingPipeline,
)


def add(value: int) -> CallableOperation:
    return CallableOperation(
        "add",
        lambda image: image + value,
        {"value": value},
    )


def reject_negative(parameters):
    if parameters["value"] < 0:
        raise InvalidOperationError("value must be non-negative")


def multiply(value: int) -> CallableOperation:
    return CallableOperation(
        "multiply",
        lambda image: image * value,
        {"value": value},
    )


class TestProcessingPipeline:
    """Test scientific data protection and pipeline behavior."""

    @pytest.mark.parametrize(
        "image",
        [
            np.arange(12, dtype=np.uint8).reshape(3, 4),
            np.arange(12, dtype=np.uint16).reshape(3, 4),
            np.arange(12, dtype=np.float32).reshape(3, 4),
            np.arange(12, dtype=np.float64).reshape(3, 4),
            np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
        ],
    )
    def test_original_and_result_are_independent(self, image):
        pipeline = ProcessingPipeline(image)
        original_before = image.copy()

        result = pipeline.apply(add(1))
        result[0, ...] = 0
        current_copy = pipeline.current
        current_copy[0, ...] = 0
        original_copy = pipeline.original
        original_copy[0, ...] = 0

        assert np.array_equal(image, original_before)
        assert np.array_equal(pipeline.original, original_before)
        assert np.array_equal(pipeline.current, original_before + 1)
        assert not np.shares_memory(pipeline.current, pipeline.original)

    def test_non_commutative_operations_are_applied_in_order(self):
        image = np.array([[2, 4]], dtype=np.uint16)
        pipeline = ProcessingPipeline(image)

        result = pipeline.apply_many([multiply(3), add(2)])

        assert np.array_equal(result, [[8, 14]])
        assert pipeline.history_as_dict() == [
            {
                "order": 1,
                "input_dtype": "uint16",
                "output_dtype": "uint16",
                "dtype_policy": "preserve",
                "name": "multiply",
                "parameters": {"value": 3},
            },
            {
                "order": 2,
                "input_dtype": "uint16",
                "output_dtype": "uint16",
                "dtype_policy": "preserve",
                "name": "add",
                "parameters": {"value": 2},
            },
        ]
        assert pipeline.history_as_json() == (
            '[{"dtype_policy": "preserve", "input_dtype": "uint16", '
            '"name": "multiply", "order": 1, "output_dtype": "uint16", '
            '"parameters": {"value": 3}}, {"dtype_policy": "preserve", '
            '"input_dtype": "uint16", "name": "add", "order": 2, '
            '"output_dtype": "uint16", "parameters": {"value": 2}}]'
        )

    def test_independent_pipelines_are_reproducible(self):
        image = np.array([[2, 4]], dtype=np.uint16)
        first = ProcessingPipeline(image)
        second = ProcessingPipeline(image)

        assert np.array_equal(
            first.apply_many([multiply(3), add(2)]), second.apply_many([multiply(3), add(2)])
        )
        assert first.history_as_json() == second.history_as_json()

    def test_reset_restores_original_and_clears_history(self):
        pipeline = ProcessingPipeline(np.array([[10, 20]], dtype=np.uint8))
        pipeline.apply(add(5))

        reset = pipeline.reset()

        assert np.array_equal(reset, [[10, 20]])
        assert pipeline.history == ()
        assert reset.dtype == np.uint8

    def test_failed_operation_does_not_change_state(self):
        pipeline = ProcessingPipeline(np.array([[1, 2]], dtype=np.uint16))
        pipeline.apply(add(1))
        before = pipeline.current
        history_before = pipeline.history

        failing = CallableOperation("failing", lambda image: (_ for _ in ()).throw(RuntimeError()))
        with pytest.raises(OperationExecutionError):
            pipeline.apply(failing)

        assert np.array_equal(pipeline.current, before)
        assert pipeline.history == history_before

    def test_undo_redo_and_intermediate_checkout_reconstruct_from_original(self):
        image = np.array([[2, 4]], dtype=np.uint16)
        pipeline = ProcessingPipeline(image, source_sha256="abc123")

        pipeline.apply_many([multiply(3), add(2)])
        assert pipeline.active_step == 2
        assert np.array_equal(pipeline.current, [[8, 14]])

        pipeline.undo()
        assert pipeline.active_step == 1
        assert np.array_equal(pipeline.current, [[6, 12]])
        assert pipeline.can_redo()

        pipeline.checkout(0)
        assert pipeline.active_step == 0
        assert np.array_equal(pipeline.current, image)
        pipeline.redo()
        pipeline.redo()
        assert np.array_equal(pipeline.current, [[8, 14]])

        scientific = pipeline.scientific_history_as_dict()
        assert scientific["source_sha256"] == "abc123"
        assert scientific["active_step"] == 2
        assert scientific["operations"][0]["operation_id"] == "multiply"
        assert scientific["operations"][0]["input_shape"] == [1, 2]
        assert scientific["operations"][0]["output_shape"] == [1, 2]
        datetime.fromisoformat(scientific["operations"][0]["timestamp_utc"])

    def test_new_operation_after_undo_invalidates_redo_branch(self):
        pipeline = ProcessingPipeline(np.array([[2]], dtype=np.uint8))
        pipeline.apply_many([add(1), multiply(3)])
        pipeline.undo()

        pipeline.apply(add(5))

        assert pipeline.active_step == 2
        assert not pipeline.can_redo()
        assert [record.spec.name for record in pipeline.history] == ["add", "add"]
        assert np.array_equal(pipeline.current, [[8]])

    def test_failed_operation_after_undo_preserves_redo_branch_and_state(self):
        pipeline = ProcessingPipeline(np.array([[2]], dtype=np.uint8))
        pipeline.apply_many([add(1), multiply(3)])
        pipeline.undo()
        before = pipeline.current
        history_before = pipeline.history
        redo_before = pipeline.redo_history
        failing = CallableOperation("failing", lambda image: (_ for _ in ()).throw(RuntimeError()))

        with pytest.raises(OperationExecutionError):
            pipeline.apply(failing)

        np.testing.assert_array_equal(pipeline.current, before)
        assert pipeline.history == history_before
        assert pipeline.redo_history == redo_before
        assert pipeline.can_redo()

    def test_failed_reconstruction_is_atomic(self):
        calls = 0

        def flaky(image):
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("reconstruction failure")
            return image + 1

        pipeline = ProcessingPipeline(np.array([[2]], dtype=np.uint8))
        pipeline.apply(CallableOperation("flaky", flaky))
        pipeline.undo()
        before = pipeline.current

        with pytest.raises(OperationExecutionError):
            pipeline.redo()

        np.testing.assert_array_equal(pipeline.current, before)
        assert pipeline.active_step == 0
        assert pipeline.can_redo()

    @pytest.mark.parametrize(
        "image",
        [
            np.array([[1]], dtype=np.uint8),
            np.array([[1]], dtype=np.uint16),
            np.array([[1.0]], dtype=np.float32),
            np.array([[1.0]], dtype=np.float64),
            np.array([[np.nan, np.inf]], dtype=np.float64),
        ],
    )
    def test_history_transitions_preserve_dtype_shape_and_original(self, image):
        pipeline = ProcessingPipeline(image)
        original = pipeline.original
        identity = CallableOperation("identity", lambda value: value.copy())

        pipeline.apply(identity)
        pipeline.undo()
        pipeline.redo()

        assert pipeline.current.dtype == image.dtype
        assert pipeline.current.shape == image.shape
        np.testing.assert_array_equal(pipeline.original, original)
        np.testing.assert_array_equal(pipeline.current, image)

    def test_failed_batch_is_atomic(self):
        pipeline = ProcessingPipeline(np.array([[1, 2]], dtype=np.uint8))
        failing = CallableOperation("failing", lambda image: np.zeros((2, 2), dtype=np.uint8))

        with pytest.raises(OperationExecutionError):
            pipeline.apply_many([add(1), failing])

        assert np.array_equal(pipeline.current, [[1, 2]])
        assert pipeline.history == ()

    def test_dtype_change_requires_explicit_policy(self):
        pipeline = ProcessingPipeline(np.array([[1, 2]], dtype=np.uint16))
        convert = CallableOperation(
            "convert",
            lambda image: image.astype(np.float32),
            preserve_dtype=True,
        )

        with pytest.raises(OperationExecutionError, match="changed dtype"):
            pipeline.apply(convert)
        assert pipeline.current.dtype == np.uint16

        explicit = CallableOperation(
            "convert",
            lambda image: image.astype(np.float32),
            preserve_dtype=False,
        )
        result = pipeline.apply(explicit)
        assert result.dtype == np.float32
        record = pipeline.history[-1]
        assert record.input_dtype == "uint16"
        assert record.output_dtype == "float32"
        assert record.dtype_policy == "explicit"

    def test_non_finite_policy_is_explicit(self):
        image = np.array([[0.0, np.nan, np.inf]], dtype=np.float32)
        preserve = ProcessingPipeline(image, non_finite_policy="preserve")
        assert np.isnan(preserve.original[0, 1])
        assert np.isinf(preserve.current[0, 2])

        with pytest.raises(InvalidImageError):
            ProcessingPipeline(image, non_finite_policy="reject")

    @pytest.mark.parametrize("non_finite", [np.nan, np.inf, -np.inf])
    def test_non_finite_operation_result_respects_policy(self, non_finite):
        operation = CallableOperation(
            "non_finite",
            lambda image: np.full_like(image, non_finite, dtype=np.float32),
        )
        rejecting = ProcessingPipeline(
            np.ones((2, 2), dtype=np.float32), non_finite_policy="reject"
        )
        with pytest.raises(OperationExecutionError):
            rejecting.apply(operation)
        assert rejecting.history == ()

        preserving = ProcessingPipeline(
            np.ones((2, 2), dtype=np.float32),
            non_finite_policy="preserve",
        )
        result = preserving.apply(operation)
        assert np.all(~np.isfinite(result))

    def test_rgb_image_has_three_channels(self):
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        pipeline = ProcessingPipeline(image)

        result = pipeline.apply(add(1))

        assert result.shape == (2, 4, 3)
        assert result.dtype == np.uint8

    @pytest.mark.parametrize(
        "image",
        [
            np.full((2, 2), 7, dtype=np.uint8),
            np.full((2, 2), 65535, dtype=np.uint16),
            np.full((2, 2), -1.5, dtype=np.float32),
        ],
    )
    def test_constant_and_extreme_values_are_preserved(self, image):
        pipeline = ProcessingPipeline(image)

        assert np.array_equal(pipeline.original, image)
        assert pipeline.original.dtype == image.dtype

    @pytest.mark.parametrize("invalid", [None, np.array([]), np.ones((2, 2, 2, 2))])
    def test_invalid_images_are_rejected(self, invalid):
        with pytest.raises(InvalidImageError):
            ProcessingPipeline(invalid)

    def test_operation_parameters_are_validated_and_serializable(self):
        parameters = {"nested": {"values": [1, 2]}}
        operation = CallableOperation("scale", lambda image: image, parameters)
        parameters["nested"]["values"].append(3)
        assert json.loads(operation.spec.to_json()) == {
            "name": "scale",
            "parameters": {"nested": {"values": [1, 2]}},
        }
        with pytest.raises(TypeError):
            operation.spec.parameters["nested"]["values"] = (4,)
        serialized = operation.spec.to_dict()
        serialized["parameters"]["nested"]["values"].append(4)
        assert json.loads(operation.spec.to_json())["parameters"]["nested"]["values"] == [1, 2]

        with pytest.raises(InvalidOperationError):
            CallableOperation("bad", lambda image: image, {"value": object()})

        for invalid in [np.nan, np.inf, -np.inf]:
            with pytest.raises(InvalidOperationError):
                CallableOperation("non_finite", lambda image: image, {"value": invalid})

        with pytest.raises(InvalidOperationError):
            CallableOperation("bad_key", lambda image: image, {1: "ambiguous"})

        with pytest.raises(InvalidOperationError):
            CallableOperation("bad_type", lambda image: image, {"value": (1, 2)})

        with pytest.raises(InvalidOperationError, match="non-negative"):
            CallableOperation(
                "validated",
                lambda image: image,
                {"value": -1},
                parameter_validator=reject_negative,
            )

    def test_history_is_immutable_and_operation_changes_do_not_rewrite_it(self):
        parameters = {"value": 2}
        operation = add(parameters["value"])
        pipeline = ProcessingPipeline(np.array([[1]], dtype=np.uint8))
        pipeline.apply(operation)
        history_before = pipeline.history_as_json()

        parameters["value"] = 99
        operation._spec = OperationSpec("changed", {"value": 99})
        with pytest.raises(TypeError):
            pipeline.history[0].spec.parameters["value"] = 99
        history_dict = pipeline.history_as_dict()
        history_dict[0]["parameters"]["value"] = 99

        assert pipeline.history_as_json() == history_before

    def test_validation_runs_on_isolated_copy(self):
        observed = []

        class MutatingValidationOperation(CallableOperation):
            def validate_input(self, image):
                image[0, 0] = 99
                observed.append(image.copy())

        source = np.array([[1, 2]], dtype=np.uint8)
        pipeline = ProcessingPipeline(source)
        pipeline.apply(MutatingValidationOperation("validated", lambda image: image + 1))

        assert observed[0][0, 0] == 99
        assert np.array_equal(pipeline.current, [[2, 3]])
        assert np.array_equal(pipeline.original, source)

    def test_validation_failure_is_atomic(self):
        pipeline = ProcessingPipeline(np.array([[1, 2]], dtype=np.uint8))

        class FailingValidationOperation(CallableOperation):
            def validate_input(self, image):
                image[0, 0] = 99
                raise RuntimeError("invalid input")

        with pytest.raises(OperationExecutionError, match="validation"):
            pipeline.apply(FailingValidationOperation("validated", lambda image: image))

        assert np.array_equal(pipeline.current, [[1, 2]])
        assert pipeline.history == ()

    def test_operation_mutation_before_failure_is_atomic(self):
        pipeline = ProcessingPipeline(np.array([[1, 2]], dtype=np.uint8))

        def mutate_then_fail(image):
            image[0, 0] = 99
            raise RuntimeError("failure")

        with pytest.raises(OperationExecutionError):
            pipeline.apply(CallableOperation("mutate_then_fail", mutate_then_fail))

        assert np.array_equal(pipeline.current, [[1, 2]])
        assert pipeline.history == ()

    def test_operation_input_is_private(self):
        observed = []

        def mutate(image):
            observed.append(image)
            image[0, 0] = 99
            return image

        source = np.array([[1, 2]], dtype=np.uint8)
        pipeline = ProcessingPipeline(source)
        pipeline.apply(CallableOperation("mutate", mutate))

        assert source[0, 0] == 1
        assert pipeline.original[0, 0] == 1
        assert observed
