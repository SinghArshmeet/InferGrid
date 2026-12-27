"""Deterministic ONNX FP32 -> FP16 strongly typed converter for TensorRT 11.

TensorRT 11 removed legacy weak typing and ``BuilderFlag.FP16``; networks must
declare tensor element types explicitly before entering ``trt.Builder``.

This converter supports two strictly labeled modes while NEVER modifying the
original FP32 ONNX artifact or source weights:
- ``fp16_io=False`` (``fp16_mixed_fp32_io``): Keeps graph input and output as
  FP32 by inserting explicit ``Cast(FP32 -> FP16)`` at graph inputs and
  ``Cast(FP16 -> FP32)`` at graph outputs. Weights and internal compute nodes
  are FP16.
- ``fp16_io=True`` (``fp16_pure``): Converts graph inputs, outputs, weights, and
  internal compute nodes to FP16 end-to-end.
"""

from __future__ import annotations

from pathlib import Path

from engine.runtime.exceptions import EngineError, EngineErrorCode

_SAFE_FP16_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "AveragePool",
        "BatchNormalization",
        "Cast",
        "Clip",
        "Concat",
        "Conv",
        "Flatten",
        "Gemm",
        "GlobalAveragePool",
        "Identity",
        "LeakyRelu",
        "MatMul",
        "MaxPool",
        "Mul",
        "Relu",
        "Reshape",
        "Sigmoid",
        "Sub",
        "Transpose",
    }
)


def _cast_float_tensor_proto(tensor_proto: object) -> object:
    """Convert a FLOAT (FP32) ``onnx.TensorProto`` to FLOAT16 with finite clamping."""
    import numpy as np

    from onnx import numpy_helper

    arr = numpy_helper.to_array(tensor_proto)  # type: ignore[arg-type]
    if arr.dtype != np.float32:
        return tensor_proto
    f16_max = float(np.finfo(np.float16).max)
    clamped = np.clip(arr, -f16_max, f16_max).astype(np.float16)
    return numpy_helper.from_array(clamped, name=tensor_proto.name)  # type: ignore[attr-defined]


def convert_onnx_fp32_to_fp16(
    source_onnx: Path,
    *,
    fp16_io: bool = False,
) -> tuple[bytes, tuple[str, ...]]:
    """Convert an FP32 ONNX graph in-memory to strongly typed FP16 ONNX bytes.

    Returns ``(converted_onnx_bytes, warnings)``. Refuses graphs containing
    unsupported operators so precision conversion never introduces silent bugs.
    """
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(source_onnx), load_external_data=True)
    unsupported = sorted(
        {str(node.op_type) for node in model.graph.node if str(node.op_type) not in _SAFE_FP16_OPS}
    )
    if unsupported:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_PRECISION,
            "Cannot safely convert ONNX graph to FP16 for TensorRT 11: "
            f"unsupported op(s) {unsupported}.",
        )

    warnings: list[str] = []
    # 1. Convert all FLOAT initializers to FLOAT16 (clamping out-of-range constants).
    new_inits = []
    clamped_count = 0
    import numpy as np

    from onnx import numpy_helper

    f16_max = float(np.finfo(np.float16).max)
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if np.any(np.abs(arr) > f16_max):
                clamped_count += 1
            new_inits.append(_cast_float_tensor_proto(init))
        else:
            new_inits.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    if clamped_count:
        warnings.append(f"Clamped {clamped_count} initializer tensor(s) to FP16 finite range.")

    # 2. Convert internal value_info and Constant node tensor values.
    for vi in model.graph.value_info:
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16

    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    attr.t.CopyFrom(_cast_float_tensor_proto(attr.t))

    if fp16_io:
        for inp in model.graph.input:
            if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
                inp.type.tensor_type.elem_type = TensorProto.FLOAT16
        for out in model.graph.output:
            if out.type.tensor_type.elem_type == TensorProto.FLOAT:
                out.type.tensor_type.elem_type = TensorProto.FLOAT16
    else:
        # Preserve FP32 external contract via explicit Cast boundaries.
        cast_in_nodes = []
        rename_in: dict[str, str] = {}
        for inp in model.graph.input:
            if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
                cast_name = f"{inp.name}__fp16_in"
                rename_in[inp.name] = cast_name
                cast_in_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[inp.name],
                        outputs=[cast_name],
                        to=TensorProto.FLOAT16,
                        name=f"infergrid_cast_in_{inp.name}",
                    )
                )
        for node in model.graph.node:
            for idx, name in enumerate(node.input):
                if name in rename_in:
                    node.input[idx] = rename_in[name]
        existing_nodes = list(model.graph.node)
        del model.graph.node[:]
        model.graph.node.extend(cast_in_nodes)
        model.graph.node.extend(existing_nodes)

        cast_out_nodes = []
        rename_out: dict[str, str] = {}
        for out in model.graph.output:
            if out.type.tensor_type.elem_type == TensorProto.FLOAT:
                internal_name = f"{out.name}__fp16_out"
                rename_out[out.name] = internal_name
                cast_out_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[internal_name],
                        outputs=[out.name],
                        to=TensorProto.FLOAT,
                        name=f"infergrid_cast_out_{out.name}",
                    )
                )
        for node in model.graph.node:
            for idx, name in enumerate(node.output):
                if name in rename_out:
                    node.output[idx] = rename_out[name]
        model.graph.node.extend(cast_out_nodes)

    onnx.checker.check_model(model)
    return model.SerializeToString(), tuple(warnings)
