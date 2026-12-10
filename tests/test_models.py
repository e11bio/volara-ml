import numpy as np
import pytest
from funlib.geometry import Coordinate

backends = pytest.mark.parametrize("kind", ["torch-pickle", "jax-msgpack"])


@backends
def test_eval_shapes_are_min_shapes_plus_pred_size_growth(saved_model, kind):
    model = saved_model(kind)

    assert model.context == Coordinate(0, 0)
    assert model.eval_input_shape == Coordinate(8, 8)
    assert model.eval_output_shape == Coordinate(8, 8)
    assert model.num_out_channels == [1]


@backends
@pytest.mark.parametrize(
    "out_range, floats",
    [((0.0, 1.0), [0.0, 0.2, 1.0]), ((-1.0, 1.0), [-1.0, -0.6, 1.0])],
)
def test_uint8_maps_linearly_onto_out_range(saved_model, kind, out_range, floats):
    model = saved_model(kind).model_copy(update={"out_range": out_range})

    converted = model.from_uint8(np.array([0, 51, 255], dtype=np.uint8))

    assert converted.dtype == np.float32
    np.testing.assert_allclose(converted, floats, rtol=0, atol=1e-6)


@backends
@pytest.mark.parametrize(
    "out_range, floats",
    [
        ((0.0, 1.0), [-0.5, 0.0, 0.5, 1.0, 1.5]),
        ((-1.0, 1.0), [-2.0, -1.0, 0.0, 1.0, 2.0]),
    ],
)
def test_to_out_dtype_maps_out_range_onto_uint8_and_clips(
    saved_model, kind, out_range, floats
):
    model = saved_model(kind).model_copy(update={"out_range": out_range})

    converted = model.to_out_dtype(np.array(floats, dtype=np.float32))

    assert converted.dtype == np.uint8
    np.testing.assert_array_equal(converted, [0, 0, 127, 255, 255])


@pytest.mark.parametrize(
    "kind",
    [
        "torch-jit",
        "torch-pickle",
        "torch-jit-checkpoint",
        "torch-pickle-checkpoint",
        "torch-pickle-statedict",
        "jax-orbax",
        "jax-msgpack",
    ],
)
def test_predict_applies_the_saved_weights(saved_model, kind):
    model = saved_model(kind)
    input_data = np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8)

    with model.predict(model.select_device(0)) as predict:
        outputs = predict(input_data)

    assert len(outputs) == 1
    np.testing.assert_array_equal(
        outputs[0], np.arange(0, 32, 0.5, dtype=np.float32).reshape(1, 1, 8, 8)
    )


def shape_model(min_output, step, growth=None, min_input=None):
    """A model config for shape arithmetic only; nothing is loaded."""
    pytest.importorskip("torch")
    from volara_ml.models import TorchModel

    return TorchModel(
        save_path="unused",
        in_channels=1,
        out_channels=1,
        out_range=(0.0, 1.0),
        min_input_shape=min_input if min_input is not None else min_output,
        min_output_shape=min_output,
        min_step_shape=step,
        pred_size_growth=growth,
    )


def test_shared_output_shape_of_one_model_is_its_eval_output_shape():
    from volara_ml.models import shared_output_shape

    model = shape_model(Coordinate(4, 2), Coordinate(8, 2), growth=Coordinate(16, 6))

    assert shared_output_shape([model]) == model.eval_output_shape == (20, 8)


def test_shared_output_shape_of_one_model_keeps_an_off_step_eval_output_shape():
    from volara_ml.models import shared_output_shape

    # 4 + 6 is not on the 4 + 4k lattice; one model still evaluates as configured.
    model = shape_model(
        Coordinate(
            4,
        ),
        Coordinate(
            4,
        ),
        growth=Coordinate(
            6,
        ),
    )

    assert shared_output_shape([model]) == (10,)


def test_shared_output_shape_is_the_smallest_common_shape_past_every_eval_shape():
    from volara_ml.models import shared_output_shape

    # Axis 0: 4 + 6k and 2 + 4k meet at 10, 22, 34, ...; the second model
    # evaluates at 14, so 22. Axis 1: both step 1, the larger eval shape wins.
    a = shape_model(Coordinate(4, 3), Coordinate(6, 1))
    b = shape_model(Coordinate(2, 1), Coordinate(4, 1), growth=Coordinate(12, 4))

    assert shared_output_shape([a, b]) == shared_output_shape([b, a]) == (22, 5)


def test_shared_output_shape_honours_a_fixed_axis():
    from volara_ml.models import shared_output_shape

    fixed = shape_model(Coordinate(1, 12), Coordinate(0, 4))
    free = shape_model(Coordinate(1, 4), Coordinate(1, 4))

    assert shared_output_shape([fixed, free]) == (1, 12)


@pytest.mark.parametrize(
    "a, b",
    [
        # 4 + 8k is always 4 mod 8; 6 + 4k never is
        ((Coordinate(4, 1), Coordinate(8, 1)), (Coordinate(6, 1), Coordinate(4, 1))),
        # a step of 0 fixes the axis at 2, below the other model's 3
        ((Coordinate(2, 1), Coordinate(0, 1)), (Coordinate(3, 1), Coordinate(1, 1))),
        # different numbers of axes
        (
            (Coordinate(4, 1), Coordinate(1, 1)),
            (
                Coordinate(
                    4,
                ),
                Coordinate(
                    1,
                ),
            ),
        ),
    ],
)
def test_shared_output_shape_rejects_models_without_a_common_shape(a, b):
    from volara_ml.models import shared_output_shape

    with pytest.raises(ValueError):
        shared_output_shape([shape_model(*a), shape_model(*b)])
