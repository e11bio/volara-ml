import numpy as np
import pytest
from funlib.geometry import Coordinate
from funlib.persistence import prepare_ds
from volara.datasets import Raw
from volara.logging import get_log_basedir, set_log_basedir

from volara_ml.blockwise import Predict


@pytest.fixture
def log_dir(tmp_path):
    """Point volara's worker logs and block-done cache at `tmp_path`."""
    previous = get_log_basedir()
    yield set_log_basedir(tmp_path / "volara_logs")
    set_log_basedir(previous)


@pytest.mark.parametrize("kind", ["torch-pickle", "jax-msgpack"])
def test_predict_writes_model_output_as_uint8_over_every_block(
    saved_model, kind, tmp_path, log_dir
):
    # Odd values: read as v / 255, halved by the model, and written with
    # out_range (0, 1) as uint8, each voxel lands on v / 2 = k + 0.5 -> k.
    # The model evaluates 8x8, so 8x16 is two blocks.
    raw_array = prepare_ds(
        store=str(tmp_path / "data.zarr/raw"),
        shape=(8, 16),
        offset=Coordinate(0, 0),
        voxel_size=Coordinate(1, 1),
        axis_names=["y", "x"],
        units=["nm", "nm"],
        dtype=np.uint8,
        mode="w",
    )
    raw_array[:] = np.arange(1, 256, 2, dtype=np.uint8).reshape(8, 16)

    prediction = Raw(store=tmp_path / "data.zarr/prediction")
    task = Predict(
        checkpoint=saved_model(kind),
        in_data=Raw(store=tmp_path / "data.zarr/raw", scale_shift=(1 / 255, 0)),
        out_data=[prediction],
    )
    task.run_blockwise(multiprocessing=False)

    written = prediction.array("r")
    assert written.dtype == np.uint8
    np.testing.assert_array_equal(
        written[:], np.arange(128, dtype=np.uint8).reshape(1, 8, 16)
    )


@pytest.mark.parametrize(
    "gpus, kinds, kwargs, expected",
    [
        (1, "torch-pickle", {}, True),
        (0, "torch-pickle", {}, False),
        (1, "torch-pickle", {"uses_gpu": False}, False),
        (0, "torch-pickle", {"uses_gpu": True}, True),
        # a JAX model keeps the base answer: it may be given a GPU
        (0, "jax-msgpack", {}, True),
        # several models: measured when any of them would be given a GPU
        (0, ["torch-pickle", "torch-pickle"], {}, False),
        (0, ["torch-pickle", "jax-msgpack"], {}, True),
    ],
)
def test_predict_has_daisy_measure_the_gpu_when_a_model_would_use_one(
    saved_model, gpus, kinds, kwargs, expected, tmp_path, log_dir, monkeypatch
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    prepare_ds(
        store=str(tmp_path / "data.zarr/raw"),
        shape=(8, 16),
        voxel_size=Coordinate(1, 1),
        dtype=np.uint8,
        mode="w",
    )
    if isinstance(kinds, list):
        checkpoint = [saved_model(kind) for kind in kinds]
    else:
        checkpoint = saved_model(kinds)

    task = Predict(
        checkpoint=checkpoint,
        in_data=Raw(store=tmp_path / "data.zarr/raw"),
        out_data=[
            Raw(store=tmp_path / f"data.zarr/prediction_{i}")
            for i in range(len(kinds) if isinstance(kinds, list) else 1)
        ],
        **kwargs,
    )

    # multiprocessing=True builds the daisy task without loading the model
    with task.task(multiprocessing=True) as daisy_task:
        assert daisy_task.uses_gpu is expected


@pytest.fixture
def shifting_model(tmp_path):
    """A valid 3x3 convolution that copies the voxel up and to the left of each
    output voxel, declared with output steps of 2 and an output of 10x10."""
    torch = pytest.importorskip("torch")
    from volara_ml.models import TorchModel

    module = torch.nn.Conv2d(1, 1, 3, bias=False)
    torch.nn.init.zeros_(module.weight)
    with torch.no_grad():
        module.weight[0, 0, 0, 0] = 1.0
    torch.save(module, tmp_path / "shift")
    return TorchModel(
        save_path=tmp_path / "shift",
        in_channels=1,
        out_channels=1,
        out_range=(0.0, 2.0),
        min_input_shape=Coordinate(4, 4),
        min_output_shape=Coordinate(2, 2),
        min_step_shape=Coordinate(2, 2),
        pred_size_growth=Coordinate(8, 8),
    )


def test_predict_runs_several_models_on_one_shared_block(
    saved_model, shifting_model, tmp_path, log_dir
):
    # The halving model evaluates 8x8 with no context; the shifting model 10x10
    # in steps of 2 with one voxel of context. Both can produce 10x10, so that
    # is the block, and the block reads one voxel around it for the shifting
    # model alone.
    raw_array = prepare_ds(
        store=str(tmp_path / "data.zarr/raw"),
        shape=(10, 20),
        offset=Coordinate(0, 0),
        voxel_size=Coordinate(1, 1),
        axis_names=["y", "x"],
        units=["nm", "nm"],
        dtype=np.uint8,
        mode="w",
    )
    raw = np.arange(1, 401, 2, dtype=np.uint16).reshape(10, 20) % 256
    raw_array[:] = raw.astype(np.uint8)

    halved = Raw(store=tmp_path / "data.zarr/halved")
    shifted = Raw(store=tmp_path / "data.zarr/shifted")
    task = Predict(
        checkpoint=[saved_model("torch-pickle"), shifting_model],
        in_data=Raw(store=tmp_path / "data.zarr/raw", scale_shift=(1 / 255, 0)),
        out_data=[halved, shifted],
    )
    assert task.write_size == Coordinate(10, 10)
    assert task.context_size == (Coordinate(1, 1), Coordinate(1, 1))

    task.run_blockwise(multiprocessing=False)

    # Odd values over out_range width 1 (halving) or 2 (shifting) land on k + 0.5.
    np.testing.assert_array_equal(halved.array("r")[:], (raw // 2)[None])
    expected_shift = np.zeros_like(raw)
    expected_shift[1:, 1:] = raw[:-1, :-1]
    np.testing.assert_array_equal(shifted.array("r")[:], (expected_shift // 2)[None])


def test_predict_needs_one_out_data_entry_per_output_of_several_models(
    saved_model, tmp_path
):
    model = saved_model("torch-pickle")
    with pytest.raises(ValueError, match="one entry"):
        Predict(
            checkpoint=[model, model],
            in_data=Raw(store=tmp_path / "raw"),
            out_data=[Raw(store=tmp_path / "out")],
        )


def test_a_one_model_list_is_the_same_task_as_the_bare_model(saved_model, tmp_path):
    model = saved_model("torch-pickle")
    in_data = Raw(store=tmp_path / "raw")

    bare = Predict(checkpoint=model, in_data=in_data, out_data=[None])
    listed = Predict(checkpoint=[model], in_data=in_data, out_data=[None])

    assert listed.checkpoint_config == bare.checkpoint_config == model
    assert listed.task_name == bare.task_name
    assert Predict.model_validate_json(listed.model_dump_json()) == listed
