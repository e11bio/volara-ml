"""``Blend`` on ``Predict``: the lattice, the weights and the accumulation as
pure functions, then the task end to end against a model whose output
depends on the whole tile."""

import numpy as np
import pytest
from funlib.geometry import Coordinate
from funlib.persistence import prepare_ds
from pydantic import ValidationError
from volara.datasets import Raw

from volara_ml.blockwise import Blend, Predict
from volara_ml.blockwise import blend as B
from volara_ml.models import TorchModel

# --------------------------------------------------------------------------- #
# the pure functions
# --------------------------------------------------------------------------- #


def test_positions_cover_the_extent_and_overhang_its_end():
    assert B.positions(500, 58, 48) == list(range(0, 481, 48))
    assert B.positions(8, 8, 4) == [0]
    assert B.positions(9, 8, 4) == [0, 4]
    assert B.positions(16, 8, 8) == [0, 8]
    assert B.positions(3, 8, 4) == [0]  # smaller than a tile
    for extent, tile, stride in [(500, 58, 48), (97, 8, 3), (8, 8, 8), (20, 6, 1)]:
        pos = B.positions(extent, tile, stride)
        assert pos[-1] + tile >= extent and pos[-1] < extent
        assert all(b - a == stride for a, b in zip(pos, pos[1:], strict=False))


def test_lattice_is_in_lattice_order():
    assert B.lattice((9, 5), (8, 4), (4, 2)) == [(0, 0), (0, 2), (4, 0), (4, 2)]


def test_linear_weight_neighbors_sum_to_one_in_the_overlap():
    w = B.linear_weight((58, 98), (10, 34))
    assert w.dtype == np.float32 and w.max() == 1 and w[29, 49] == 1
    np.testing.assert_allclose(w[:10, 49] + w[-10:, 49], 1, rtol=1e-6)
    np.testing.assert_allclose(w[29, :34] + w[29, -34:], 1, rtol=1e-6)
    assert np.all(B.linear_weight((8, 8), (0, 0)) == 1)  # no overlap: abutting


def test_chessboard_weight_is_the_distance_to_the_outside():
    w = B.chessboard_weight((5, 7))
    assert w.dtype == np.float32 and w.shape == (5, 7)
    assert w[2, 3] == 3 and w[0, 3] == 1 and w[2, 0] == 1 and w[1, 1] == 2
    assert np.array_equal(w, w[::-1]) and np.array_equal(w, w[:, ::-1])


def test_tile_weight_dispatches_on_the_kind():
    assert np.array_equal(
        B.tile_weight("linear", (8, 8), (4, 4)), B.linear_weight((8, 8), (4, 4))
    )
    assert np.array_equal(
        B.tile_weight("chessboard", (8, 8), (4, 4)), B.chessboard_weight((8, 8))
    )


def test_reach_is_the_lattice_neighbors_that_still_overlap():
    assert B.reach((8, 8), (4, 4)) == (Coordinate(4, 4), Coordinate(4, 4))
    assert B.reach((8, 8), (3, 5)) == (Coordinate(6, 5), Coordinate(5, 3))
    assert B.reach((58, 98), (48, 64)) == (Coordinate(48, 64), Coordinate(10, 34))
    assert B.reach((8,), (8,)) == (Coordinate(0), Coordinate(0))


def _position_dependent_forward(field, tile):
    """A forward whose output differs between the tiles covering a voxel."""

    def forward(position):
        window = tuple(slice(o, o + t) for o, t in zip(position, tile, strict=True))
        out = np.zeros((2, *tile), dtype=np.float32)
        part = field[(slice(None), *window)]
        out[(slice(None), *(slice(0, n) for n in part.shape[1:]))] = part
        return [out + 0.01 * sum(position), out * 2]

    return forward


@pytest.mark.parametrize("kind", ["linear", "chessboard"])
@pytest.mark.parametrize("box", [(5, 7, 9), (9, 12, 10), (1, 23, 19), (17, 23, 19)])
def test_blocks_equal_the_whole_region_bit_for_bit(kind, box):
    shape, tile, stride = (17, 23, 19), (6, 8, 8), (4, 5, 5)
    field = np.random.default_rng(0).random((2, *shape)).astype(np.float32)
    forward = _position_dependent_forward(field, tile)
    tiles = B.lattice(shape, tile, stride)
    weight = B.tile_weight(kind, tile, stride)
    whole = B.blended(*B.accumulate(forward, tiles, tile, weight, (0, 0, 0), shape)[:2])

    for lo in B.lattice(shape, box, box):
        extent = tuple(
            min(b, n - low) for b, n, low in zip(box, shape, lo, strict=True)
        )
        totals, weight_sum, ran = B.accumulate(forward, tiles, tile, weight, lo, extent)
        assert ran <= len(tiles)
        region = (
            slice(None),
            *(slice(low, low + n) for low, n in zip(lo, extent, strict=True)),
        )
        for part, full in zip(B.blended(totals, weight_sum), whole, strict=True):
            assert part.dtype == np.float32
            np.testing.assert_array_equal(part, full[region])


def test_accumulate_blends_a_constant_exactly_and_counts_the_tiles():
    tile, stride, shape = (6, 8), (4, 5), (17, 23)
    tiles = B.lattice(shape, tile, stride)
    totals, weight_sum, ran = B.accumulate(
        lambda p: [np.full((3, *tile), 0.6, np.float32)],
        tiles,
        tile,
        B.chessboard_weight(tile),
        (0, 0),
        shape,
    )
    assert ran == len(tiles) == 4 * 4  # starts 0, 4, 8, 12 and 0, 5, 10, 15
    np.testing.assert_allclose(B.blended(totals, weight_sum)[0], 0.6, rtol=1e-6)
    assert weight_sum.min() > 0


def test_accumulate_rejects_a_box_no_tile_meets():
    with pytest.raises(ValueError, match="no tile meets"):
        B.accumulate(
            lambda p: [np.zeros((1, 4, 4), np.float32)],
            [(0, 0)],
            (4, 4),
            np.ones((4, 4)),
            (8, 8),
            (2, 2),
        )


# --------------------------------------------------------------------------- #
# the task
# --------------------------------------------------------------------------- #


def _trace(tmp_path, module, example_shape):
    torch = pytest.importorskip("torch")
    path = tmp_path / "model"
    torch.jit.save(torch.jit.trace(module, torch.rand(1, 1, *example_shape)), path)
    return path


def _window_mean_model(tmp_path):
    """A model whose every output voxel depends on the whole 8x8 window: the
    input minus the window's mean plus one half. Two tiles covering a voxel
    disagree, so a seam shows unless the tiles are blended."""
    torch = pytest.importorskip("torch")

    class WindowMean(torch.nn.Module):
        def forward(self, x):
            return x - x.mean(dim=(2, 3), keepdim=True) + 0.5

    return TorchModel(
        save_path=_trace(tmp_path, WindowMean(), (8, 8)),
        in_channels=1,
        out_channels=1,
        out_range=(0.0, 1.0),
        min_input_shape=Coordinate(8, 8),
        min_output_shape=Coordinate(8, 8),
        min_step_shape=Coordinate(1, 1),
    )


def _halve_crop_model(tmp_path):
    """Halves and crops one voxel per side: a model with a valid context of
    one, translation-equivariant, so blending cannot change its result."""
    torch = pytest.importorskip("torch")

    class HalveCrop(torch.nn.Module):
        def forward(self, x):
            return 0.5 * x[:, :, 1:-1, 1:-1]

    return TorchModel(
        save_path=_trace(tmp_path, HalveCrop(), (10, 10)),
        in_channels=1,
        out_channels=1,
        out_range=(0.0, 1.0),
        min_input_shape=Coordinate(10, 10),
        min_output_shape=Coordinate(8, 8),
        min_step_shape=Coordinate(1, 1),
    )


def _raw(tmp_path, data, offset=(0, 0), voxel_size=(1, 1)):
    array = prepare_ds(
        store=str(tmp_path / "data.zarr/raw"),
        shape=data.shape,
        offset=Coordinate(offset),
        voxel_size=Coordinate(voxel_size),
        axis_names=["y", "x"],
        units=["nm", "nm"],
        dtype=np.uint8,
        mode="w",
    )
    array[:] = data
    return Raw(store=tmp_path / "data.zarr/raw", scale_shift=(1 / 255, 0))


def _predict(tmp_path, model, raw, name, blend=None):
    out = Raw(store=tmp_path / f"data.zarr/{name}")
    Predict(checkpoint=model, in_data=raw, out_data=[out], blend=blend).run_blockwise(
        multiprocessing=False
    )
    return out.array("r")[:]


def test_blended_blocks_agree_with_each_other_and_with_the_whole_region(
    tmp_path, log_dir
):
    torch = pytest.importorskip("torch")
    model = _window_mean_model(tmp_path)
    data = np.random.default_rng(1).integers(0, 256, (20, 28), dtype=np.uint8)
    raw = _raw(tmp_path, data, offset=(4, 9), voxel_size=(2, 3))

    abutting = _predict(tmp_path, model, raw, "abutting")
    one = _predict(tmp_path, model, raw, "one", Blend(stride=Coordinate(4, 4), block=1))
    three = _predict(
        tmp_path, model, raw, "three", Blend(stride=Coordinate(4, 4), block=3)
    )

    assert one.shape == abutting.shape == (1, 20, 28) and one.dtype == np.uint8
    np.testing.assert_array_equal(one, three)  # the block size does not show
    assert np.any(one != abutting)  # and the blend is not a no-op

    # the same voxels from the pure functions over the whole region at once
    module = torch.jit.load(model.save_path)
    scaled = raw.array("r")[
        :
    ]  # the dataset's own scaling; the lattice does not overhang here
    assert scaled.shape == (20, 28) and scaled.dtype == np.float32

    def forward(position):
        y, x = position
        with torch.no_grad():
            out = module(torch.from_numpy(scaled[y : y + 8, x : x + 8])[None, None])
        return [out[0].numpy()]

    tiles = B.lattice((20, 28), (8, 8), (4, 4))
    totals, weight_sum, _ = B.accumulate(
        forward,
        tiles,
        (8, 8),
        B.tile_weight("linear", (8, 8), (4, 4)),
        (0, 0),
        (20, 28),
    )
    expected = model.to_out_dtype(B.blended(totals, weight_sum)[0])
    np.testing.assert_array_equal(one, expected)


def test_a_model_with_context_blends_to_its_abutting_prediction(tmp_path, log_dir):
    # Odd values halved land on k + 0.5 whichever tiles are averaged, so the
    # uint8 result is k either way; the context is read beyond the array as
    # zeros on both paths.
    model = _halve_crop_model(tmp_path)
    raw = _raw(tmp_path, np.arange(1, 256, 2, dtype=np.uint8).reshape(8, 16))
    expected = np.arange(128, dtype=np.uint8).reshape(1, 8, 16)

    np.testing.assert_array_equal(_predict(tmp_path, model, raw, "abutting"), expected)
    for kind in ("linear", "chessboard"):
        blend = Blend(stride=Coordinate(3, 5), weight=kind, block=2)
        np.testing.assert_array_equal(
            _predict(tmp_path, model, raw, kind, blend), expected
        )


def test_a_block_of_zeros_is_skipped_as_without_blending(tmp_path, log_dir):
    model = _window_mean_model(tmp_path)
    data = np.random.default_rng(2).integers(1, 256, (16, 8), dtype=np.uint8)
    data[:8] = 0  # the first block; its tiles would predict 0.5 there
    raw = _raw(tmp_path, data)

    out = _predict(tmp_path, model, raw, "out", Blend(stride=Coordinate(4, 4), block=2))

    assert np.all(out[0, :8] == 0) and np.any(out[0, 8:] != 0)


def test_the_task_geometry_with_a_blend(tmp_path):
    model = _halve_crop_model(tmp_path)  # tiles 8x8 out of 10x10, context 1
    raw = _raw(tmp_path, np.zeros((8, 16), np.uint8), voxel_size=(2, 3))
    task = Predict(
        checkpoint=model, in_data=raw, out_data=[Raw(store=tmp_path / "data.zarr/out")]
    )
    assert task.write_size == Coordinate(16, 24) and task.context_size == Coordinate(
        2, 3
    )

    task = task.model_copy(update={"blend": Blend(stride=Coordinate(3, 4), block=2)})
    assert task.write_size == Coordinate(12, 24)  # two strides, in world units
    # below: the neighbors still overlapping, (ceil(8/3) - 1) * 3 and (ceil(8/4) - 1) * 4;
    # above: one tile's overhang, 8 - 3 and 8 - 4; plus the model's own context
    assert task.context_size == (Coordinate(14, 15), Coordinate(12, 15))


def test_a_blend_the_tile_cannot_hold_is_rejected(tmp_path):
    model = _window_mean_model(tmp_path)
    raw = _raw(tmp_path, np.zeros((8, 8), np.uint8))
    out = [Raw(store=tmp_path / "data.zarr/out")]
    with pytest.raises(ValidationError, match="exceeds"):
        Predict(
            checkpoint=model,
            in_data=raw,
            out_data=out,
            blend=Blend(stride=Coordinate(4, 9)),
        )
    with pytest.raises(ValidationError, match="axes"):
        Predict(
            checkpoint=model,
            in_data=raw,
            out_data=out,
            blend=Blend(stride=Coordinate(4, 4, 4)),
        )
    with pytest.raises(ValidationError, match="at least 1"):
        Blend(stride=Coordinate(0, 4))
    with pytest.raises(ValidationError):
        Blend(stride=Coordinate(4, 4), block=0)
    with pytest.raises(ValidationError):
        Blend.model_validate({"stride": [4, 4], "weight": "gaussian"})
