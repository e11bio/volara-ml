.. _sec_overview:

Overview
========

What is `volara-ml`?
^^^^^^^^^^^^^^^^^^^^

`volara-ml` is an ML library for blockwise prediction of large `N` dimensional datasets.
It uses the framework of the `volara` `BlockwiseTask` class to provide a simple interface for running
models in a variety of blockwise settings from serial execution without multiprocessing for debugging
to distributed execution on compute clusters via `volara.workers`.

Blending overlapping tiles
^^^^^^^^^^^^^^^^^^^^^^^^^^

``Predict`` writes each block from one forward pass over the block grown by the
model's context. That is exact for a model with a valid-convolution context: a
voxel's prediction depends on a bounded receptive field, so abutting tiles
agree and the prediction has no seams. A model whose output depends on the
whole input window, such as a transformer with global attention, or any
network with global pooling or normalization over the window, has no context
that makes tiles independent: neighboring tiles disagree at their shared
faces and the prediction shows the tiling. For such a model, set ``blend`` on
the task to predict overlapping tiles and average them with a weight that
trusts a tile least at its faces:

.. code-block:: python

    from volara_ml.blockwise import Blend, Predict

    Predict(
        checkpoint=model,
        in_data=raw,
        out_data=[prediction],
        blend=Blend(stride=Coordinate(32, 64, 64), weight="linear", block=4),
    )

``stride`` is the lattice step in voxels per axis, so tiles overlap by the
model's evaluation output shape minus the stride; ``weight`` is ``linear`` (a
ramp over the overlap, so neighbors sum to one) or ``chessboard`` (a pyramid
over the whole tile); ``block`` is the daisy block size in strides. Each block
is computed from the tiles that meet it, in lattice order, so the result does
not depend on the block size or on the number of workers, and blocks need no
read/write ordering. The cost is the forward passes per voxel, the product of
tile over stride per axis, times a block overhead for the tiles on block
faces, which a larger block amortizes. See :class:`volara_ml.blockwise.Blend`.
