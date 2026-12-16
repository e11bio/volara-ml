import logging
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from typing import Annotated, Literal

import daisy
import gunpowder as gp
import numpy as np
from funlib.geometry import Coordinate, Roi
from funlib.persistence import Array
from gunpowder import ArrayKey, Batch, BatchProvider
from gunpowder.nodes.generic_predict import GenericPredict
from pydantic import Field, model_validator
from volara.blockwise import BlockwiseTask
from volara.datasets import LSD, Affs, Dataset, Raw

from ..models import JaxModel, Model, TorchModel, shared_output_shape

logger = logging.getLogger(__file__)


class ArraySource(BatchProvider):
    def __init__(self, key: ArrayKey, array: Array):
        self.key = key
        self.array = array

    def setup(self):
        spec = gp.ArraySpec(self.array.roi, self.array.voxel_size)
        self.provides(self.key, spec)

    def provide(self, request):
        outputs = Batch()
        data = self.array[request[self.key].roi]
        outputs[self.key] = gp.Array(
            data=data,
            spec=gp.ArraySpec(
                roi=request[self.key].roi,
                voxel_size=self.array.voxel_size,
            ),
        )
        return outputs


class ArrayWrite(gp.BatchFilter):
    def __init__(self, key: ArrayKey, array: Array, to_out_dtype: Callable):
        self.key = key
        self.array = array
        self.to_out_dtype = to_out_dtype

    def setup(self):
        self.updates(self.key, self.spec[self.key].copy())

    def process(self, batch, request):
        write_roi = request[self.key].roi.intersect(self.array.roi)
        data = batch[self.key].crop(write_roi).data
        self.array[write_roi] = self.to_out_dtype(data)


class CallablePredict(GenericPredict):
    """A framework-agnostic predict node that wraps a predict callable.

    With `context` (lower and upper, in world units) the input is cropped to the
    requested output ROI grown by that context before it is passed to the
    callable, so models that need less context than the input carries can share
    it.
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], list[np.ndarray]],
        input_key: ArrayKey,
        output_keys: dict[int, ArrayKey],
        spawn_subprocess: bool = False,
        context: tuple[Coordinate, Coordinate] | None = None,
    ):
        self._predict_fn = predict_fn
        self._context = context
        inputs = {0: input_key}
        super().__init__(inputs, output_keys, spawn_subprocess=spawn_subprocess)

    def predict(self, batch, request):
        requested = [key for key in self.outputs.values() if key in request]
        if not requested:
            return
        input_array = batch[self.inputs[0]]
        if self._context is not None:
            input_array = input_array.crop(
                request[requested[0]].roi.grow(*self._context), copy=False
            )
        outputs = self._predict_fn(input_array.data)
        for idx, key in self.outputs.items():
            if key in request:
                spec = self.spec[key].copy()
                spec.roi = request[key].roi
                batch.arrays[key] = gp.Array(outputs[idx], spec)


OutDataType = Annotated[
    Raw | Affs | LSD,
    Field(discriminator="dataset_type"),
]


ModelConfig = Annotated[
    TorchModel | JaxModel,
    Field(discriminator="model_type"),
]


class Predict(BlockwiseTask):
    """Run one or more models over `in_data`, block by block.

    With a list of models, every block is read once and passed to each model, and
    `out_data` lists the outputs of every model in order: the first model's
    outputs, then the second's, and so on. All models then share one block size:
    the smallest output shape that each of them can produce and that is at least
    each model's `eval_output_shape` (see
    :func:`volara_ml.models.shared_output_shape`). Each model gets its own
    context around the block, and the block reads the largest of them. Every
    model is loaded on the worker's device at the same time.
    """

    task_type: Literal["predict"] = "predict"
    checkpoint: ModelConfig | list[ModelConfig]
    in_data: Raw
    out_data: list[OutDataType | None]

    # volara declares these base fields as `str` and `bool`; narrowing them is
    # how every volara task fixes its value. Drop the ignores once volara types
    # the base fields so that a narrowed override is accepted.
    fit: Literal["overhang"] = "overhang"  # ty: ignore[invalid-mutable-override]
    read_write_conflict: Literal[False] = False  # ty: ignore[invalid-mutable-override]

    @model_validator(mode="after")
    def _check_models(self) -> "Predict":
        if not isinstance(self.checkpoint, list):
            return self
        if len(self.checkpoint) == 0:
            raise ValueError("`checkpoint` needs at least one model")
        if len(self.checkpoint) == 1:
            return self
        in_channels = {model.in_channels for model in self.checkpoint}
        if len(in_channels) > 1:
            raise ValueError(
                f"All models read the same input, but they expect different "
                f"numbers of input channels: {sorted(in_channels)}"
            )
        num_outputs = sum(len(model.num_out_channels) for model in self.checkpoint)
        if len(self.out_data) != num_outputs:
            raise ValueError(
                f"With several models, `out_data` needs one entry (or None) per "
                f"model output: the models have {num_outputs} outputs, "
                f"`out_data` has {len(self.out_data)} entries"
            )
        shared_output_shape(self.checkpoint)
        return self

    @model_validator(mode="after")
    def _measure_the_gpu_when_workers_may_use_one(self) -> "Predict":
        """``uses_gpu`` (volara's flag that has daisy record each block's
        GPU memory and utilisation) defaults to what the model says of the
        machine the task is built on: on for a model that would be given a
        GPU there, off for a prediction on the CPU. With several models it
        is on when any of them would be given a GPU. Workers choose their
        device themselves (``select_device``), so when they run on other
        machines than the one building the task, pass ``uses_gpu``."""
        if "uses_gpu" not in self.model_fields_set:
            self.uses_gpu = any(
                model.may_use_gpu() for model in self.checkpoint_configs
            )
        return self

    @property
    def out_array_dtype(self) -> np.dtype:
        return np.dtype(np.uint8)

    @property
    def checkpoint_config(self) -> Model:
        """The model, when `checkpoint` holds exactly one."""
        if isinstance(self.checkpoint, list):
            if len(self.checkpoint) == 1:
                return self.checkpoint[0]
            raise ValueError(
                "`checkpoint` holds several models; use `checkpoint_configs`"
            )
        return self.checkpoint

    @property
    def checkpoint_configs(self) -> list[Model]:
        """Every model, in the order their outputs appear in `out_data`."""
        if isinstance(self.checkpoint, list):
            return list(self.checkpoint)
        return [self.checkpoint_config]

    @property
    def _outputs(self) -> list[tuple[int, int, OutDataType | None]]:
        """`(model index, output index within that model, out_data entry)` for
        every entry of `out_data`."""
        owners = [
            (i, j)
            for i, model in enumerate(self.checkpoint_configs)
            for j in range(len(model.num_out_channels))
        ]
        return [
            (i, j, out_data)
            for (i, j), out_data in zip(owners, self.out_data, strict=False)
        ]

    def _model_context(self, model: Model) -> tuple[Coordinate, Coordinate]:
        """A model's lower and upper context, in world units."""
        context = model.context
        if isinstance(context, Coordinate):
            return (context * self.voxel_size, context * self.voxel_size)
        elif isinstance(context[0], Coordinate) and isinstance(context[1], Coordinate):
            return (context[0] * self.voxel_size, context[1] * self.voxel_size)
        else:
            raise NotImplementedError(
                f"Unsupported context {context} type: {type(context)}. Expected Coordinate or tuple of Coordinates."
            )

    @property
    def write_roi(self) -> Roi:
        in_data_roi = self.in_data.array("r").roi
        if self.roi is not None:
            return in_data_roi.intersect(self.roi)
        else:
            return in_data_roi

    @property
    def voxel_size(self) -> Coordinate:
        return self.in_data.array("r").voxel_size

    @property
    def write_size(self) -> Coordinate:
        return shared_output_shape(self.checkpoint_configs) * self.voxel_size

    @property
    def context_size(self) -> Coordinate | tuple[Coordinate, Coordinate]:
        contexts = [self._model_context(model) for model in self.checkpoint_configs]
        lower = Coordinate(map(max, zip(*(low for low, _ in contexts), strict=True)))
        upper = Coordinate(map(max, zip(*(high for _, high in contexts), strict=True)))
        if len(contexts) == 1 and isinstance(
            self.checkpoint_configs[0].context, Coordinate
        ):
            return lower
        return (lower, upper)

    @property
    def task_name(self) -> str:
        return f"{'-'.join(dataset.name for dataset in self.output_datasets)}-{self.task_type}"

    @property
    def output_datasets(self) -> list[Dataset]:
        return [out_data for out_data in self.out_data if out_data is not None]

    def drop_artifacts(self):
        for out_data in self.out_data:
            if out_data is not None:
                out_data.drop()

    def init(self):
        self.init_out_array()

    def init_out_array(self):
        # TODO: hardcoding assuming channels first :/
        in_data = self.in_data.array("r")
        units = in_data.units
        axis_names = in_data.axis_names[-in_data.voxel_size.dims :]
        types = in_data.types[-in_data.voxel_size.dims :]
        models = self.checkpoint_configs
        for model_index, output_index, out_data in self._outputs:
            num_channels = models[model_index].num_out_channels[output_index]
            if num_channels is None:
                num_channels = self.in_data.array("r").shape[0]
            if out_data is not None:
                shape = (num_channels, *(self.write_roi.shape / self.voxel_size))
                chunk_shape = (num_channels, *self.write_size / self.voxel_size)
                out_data.prepare(
                    shape=shape,
                    chunk_shape=chunk_shape,
                    offset=self.write_roi.offset,
                    voxel_size=self.voxel_size,
                    units=units,
                    axis_names=[f"{out_data.name}^"] + axis_names,
                    types=[out_data.name] + types,
                    dtype=self.out_array_dtype,
                )

    @contextmanager
    def process_block_func(self):
        try:
            worker_id = daisy.Client().worker_id
        except KeyError:
            worker_id = 0
        models = self.checkpoint_configs
        devices = [model.select_device(worker_id) for model in models]

        logging.info(f"using devices {devices}")

        input_key = gp.ArrayKey("INPUT_KEY")
        output_keys = [
            gp.ArrayKey(f"OUTPUT_KEY_{i}") for i in range(len(self.out_data))
        ]
        outputs = self._outputs

        in_array = self.in_data.array("r")

        with ExitStack() as stack:
            predict_fns = [
                stack.enter_context(model.predict(device))
                for model, device in zip(models, devices, strict=True)
            ]
            pipeline = ArraySource(input_key, in_array)

            pipeline += gp.Pad(input_key, size=None)

            if in_array.channel_dims < 2:
                pipeline += gp.Stack(1)
            if in_array.channel_dims < 1:
                pipeline += gp.Stack(1)

            for model_index, (model, predict_fn) in enumerate(
                zip(models, predict_fns, strict=True)
            ):
                model_output_keys = {
                    output_index: output_key
                    for output_key, (i, output_index, out_data) in zip(
                        output_keys, outputs, strict=False
                    )
                    if i == model_index and out_data is not None
                }
                if not model_output_keys:
                    continue
                pipeline += CallablePredict(
                    predict_fn=predict_fn,
                    input_key=input_key,
                    output_keys=model_output_keys,
                    spawn_subprocess=self.num_cache_workers is not None
                    and self.num_cache_workers > 1,
                    context=self._model_context(model) if len(models) > 1 else None,
                )

            pipeline += gp.Squeeze(
                [
                    output_key
                    for i, output_key in enumerate(output_keys)
                    if self.out_data[i] is not None
                ]
            )

            for output_key, (model_index, _, out_data) in zip(
                output_keys, outputs, strict=False
            ):
                if out_data is not None:
                    pipeline += ArrayWrite(
                        output_key,
                        Dataset.array(out_data, "a"),
                        models[model_index].to_out_dtype,
                    )

            print("Starting prediction...")

            with gp.build(pipeline):

                def process_block(block):
                    if np.count_nonzero(in_array.to_ndarray(block.write_roi)) == 0:
                        return

                    request = gp.BatchRequest()
                    request[input_key] = gp.ArraySpec(roi=block.read_roi)
                    for i, output_key in enumerate(output_keys):
                        if self.out_data[i] is not None:
                            request[output_key] = gp.ArraySpec(roi=block.write_roi)
                    pipeline.request_batch(request)

                yield process_block
