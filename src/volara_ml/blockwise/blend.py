"""Blending overlapping tiles, for models whose output depends on where the
tile was cut.

A model with a valid-convolution context predicts every voxel from a bounded
receptive field, so abutting tiles agree exactly and
:class:`~volara_ml.blockwise.Predict` writes each block from one forward pass
over the block grown by that context. A model whose output depends on the
whole input window (global attention in a transformer, global pooling,
normalization over the window) has no context that makes tiles independent:
neighboring tiles disagree at their shared faces and the prediction shows
the tiling. The usual remedy is to predict overlapping tiles and average
them with a weight that trusts a tile least at its faces.

:class:`Blend` configures that on ``Predict``. The tiles are the model's
evaluation window, placed on a lattice over the task's write ROI every
``stride`` voxels per axis from its start (the last tile overhangs the end,
as blocks do). Every output voxel is the weighted mean of the tiles that
cover it. A daisy block of ``block`` strides per axis is computed from the
tiles that meet it, in lattice order, each adding only its part inside the
block, so a block's result is bit for bit the same part of a single
whole-region pass whatever the block size, and blocks need no read/write
ordering. A tile that meets two blocks is run by both, so the forward
passes per voxel are ``prod(tile / stride)`` times
``prod(1 + (ceil(tile / stride) - 1) / block)``; a larger block amortizes
the second factor.

The functions below are the lattice, the weights and the accumulation on
plain arrays; ``Predict`` supplies the reads and the forward pass.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from funlib.geometry import Coordinate
from pydantic import field_validator
from volara.utils import PydanticCoordinate, StrictBaseModel

Position = tuple[int, ...]
"""A tile's output start in voxels from the write ROI's start."""


class Blend(StrictBaseModel):
    """Overlapping, blended tiles for :class:`~volara_ml.blockwise.Predict`."""

    stride: PydanticCoordinate
    """
    The lattice step in voxels per axis: a tile starts every ``stride``
    voxels, so lattice neighbors overlap by the model's evaluation output
    shape minus ``stride``. At most that output shape, and equal to it on an
    axis means abutting tiles along that axis.
    """
    weight: Literal["linear", "chessboard"] = "linear"
    """
    How the tiles covering a voxel are weighted. ``linear``: 1 inside a tile
    and a linear ramp down over the overlap at each face, so two lattice
    neighbors sum to one in their overlap and a voxel outside every overlap
    keeps its tile's prediction unchanged. ``chessboard``: the chessboard
    distance to the tile's outside, a pyramid that trusts a tile least at its
    faces and most at its center whatever the overlap.
    """
    block: int = 4
    """
    The daisy block size in strides per axis. A block runs every tile that
    meets it and a tile on a block face is run by both blocks, so a larger
    block runs fewer tiles per voxel at the cost of more memory per block.
    """

    @field_validator("stride")
    @classmethod
    def _positive(cls, stride: Coordinate) -> Coordinate:
        if any(s < 1 for s in stride):
            raise ValueError(f"stride must be at least 1 on every axis, got {stride}")
        return stride

    @field_validator("block")
    @classmethod
    def _at_least_one(cls, block: int) -> int:
        if block < 1:
            raise ValueError(f"block must be at least 1 stride, got {block}")
        return block


def positions(extent: int, tile: int, stride: int) -> list[int]:
    """Tile starts along one axis: 0 and every ``stride`` after it until a
    tile reaches ``extent``. The last tile may overhang the extent."""
    pos = [0]
    while pos[-1] + tile < extent:
        pos.append(pos[-1] + stride)
    return pos


def lattice(
    shape: Sequence[int], tile: Sequence[int], stride: Sequence[int]
) -> list[Position]:
    """Every tile's output start over ``shape``, in lattice order."""
    axes = [positions(n, t, s) for n, t, s in zip(shape, tile, stride, strict=True)]
    return list(itertools.product(*axes))


def linear_weight(tile: Sequence[int], overlap: Sequence[int]) -> np.ndarray:
    """1 inside the tile and a linear ramp over the ``overlap`` planes at each
    face, per axis; two lattice neighbors sum to one in their overlap."""
    weight = np.ones(tuple(tile), dtype=np.float32)
    for axis, (extent, o) in enumerate(zip(tile, overlap, strict=True)):
        if o <= 0:
            continue
        ramp = np.ones(extent, dtype=np.float32)
        rise = (np.arange(o, dtype=np.float32) + 1) / (o + 1)
        ramp[:o] = rise
        ramp[-o:] = np.minimum(ramp[-o:], rise[::-1])
        view = [1] * len(tile)
        view[axis] = -1
        weight = weight * ramp.reshape(view)
    return weight


def chessboard_weight(tile: Sequence[int]) -> np.ndarray:
    """The chessboard distance to the tile's outside: the distance to the
    nearer face plus one, per axis, minimized over the axes."""
    weight: np.ndarray | None = None
    for axis, extent in enumerate(tile):
        ramp = (
            np.minimum(np.arange(extent), extent - 1 - np.arange(extent)) + 1
        ).astype(np.float32)
        view = [1] * len(tile)
        view[axis] = -1
        ramp = ramp.reshape(view)
        weight = ramp if weight is None else np.minimum(weight, ramp)
    assert weight is not None
    return np.broadcast_to(weight, tuple(tile)).astype(np.float32)


def tile_weight(
    kind: Literal["linear", "chessboard"], tile: Sequence[int], stride: Sequence[int]
) -> np.ndarray:
    """The weight of one tile's prediction, shaped like its output."""
    if kind == "linear":
        return linear_weight(tile, [t - s for t, s in zip(tile, stride, strict=True)])
    return chessboard_weight(tile)


def reach(tile: Sequence[int], stride: Sequence[int]) -> tuple[Coordinate, Coordinate]:
    """How far the tiles meeting a block whose faces lie on the lattice reach
    beyond it, in voxels: ``(below, above)``. Below, the lattice neighbors
    that still overlap the block's first plane; above, one tile's overhang."""
    below = Coordinate((-(-t // s) - 1) * s for t, s in zip(tile, stride, strict=True))
    above = Coordinate(t - s for t, s in zip(tile, stride, strict=True))
    return below, above


def meeting(
    tiles: Sequence[Position],
    tile: Sequence[int],
    lo: Sequence[int],
    shape: Sequence[int],
) -> list[Position]:
    """The tiles whose output meets the box ``[lo, lo + shape)``, in lattice order."""
    return [
        p
        for p in tiles
        if all(
            o < low + n and o + t > low
            for o, t, low, n in zip(p, tile, lo, shape, strict=True)
        )
    ]


def accumulate(
    forward: Callable[[Position], Sequence[np.ndarray]],
    tiles: Sequence[Position],
    tile: Sequence[int],
    weight: np.ndarray,
    lo: Sequence[int],
    shape: Sequence[int],
) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Every meeting tile's weighted outputs summed over the box
    ``[lo, lo + shape)``.

    ``forward(position)`` returns the tile's outputs, each ``(channels,
    *tile)``. Returns the weighted sums, one ``(channels, *shape)`` float32
    array per output, the ``shape`` weight sum, and the number of tiles run.
    The tiles are run in lattice order and each adds only its part inside the
    box, so every voxel receives the same values in the same order as in a box
    covering the whole lattice: the sums over a box equal that part of the
    whole region's sums bit for bit.
    """
    totals: list[np.ndarray] | None = None
    weight_sum = np.zeros(tuple(shape), dtype=np.float32)
    mine = meeting(tiles, tile, lo, shape)
    for position in mine:
        outputs = forward(position)
        if totals is None:
            totals = [
                np.zeros((output.shape[0], *shape), dtype=np.float32)
                for output in outputs
            ]
        inside = tuple(
            slice(max(o, low) - o, min(o + t, low + n) - o)
            for o, t, low, n in zip(position, tile, lo, shape, strict=True)
        )
        window = tuple(
            slice(max(o, low) - low, min(o + t, low + n) - low)
            for o, t, low, n in zip(position, tile, lo, shape, strict=True)
        )
        part = weight[inside]
        for total, output in zip(totals, outputs, strict=True):
            total[(slice(None), *window)] += output[(slice(None), *inside)] * part
        weight_sum[window] += part
    if totals is None:
        raise ValueError(
            f"no tile meets the box at {tuple(lo)} of shape {tuple(shape)}"
        )
    return totals, weight_sum, len(mine)


def blended(totals: Sequence[np.ndarray], weight_sum: np.ndarray) -> list[np.ndarray]:
    """The weighted means of :func:`accumulate`'s sums."""
    denominator = np.maximum(weight_sum, np.float32(1e-8))[None]
    return [total / denominator for total in totals]
