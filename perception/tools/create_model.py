"""Regenerate the image-to-image ONNX integration model (optional tooling)."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

image_shape = [1, 3, 32, 32]
image_input = helper.make_tensor_value_info("image", TensorProto.FLOAT, image_shape)
image_output = helper.make_tensor_value_info("darkened", TensorProto.FLOAT, image_shape)
half = helper.make_tensor("half", TensorProto.FLOAT, [], [0.5])
graph = helper.make_graph(
    [helper.make_node("Mul", ["image", "half"], ["darkened"])],
    "DarkenImage",
    [image_input],
    [image_output],
    [half],
)
model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 21)])
model.ir_version = 10
onnx.checker.check_model(model)
output = Path(__file__).resolve().parents[1] / "models" / "darken_image.onnx"
onnx.save(model, output)
print(f"Created {output}")
