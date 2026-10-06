from pathlib import Path

import onnx
from onnx import helper, TensorProto

# Input: x, shape [3], float32
input_tensor = helper.make_tensor_value_info(
    "x",
    TensorProto.FLOAT,
    [3]
)

# Output: y, shape [3], float32
output_tensor = helper.make_tensor_value_info(
    "y",
    TensorProto.FLOAT,
    [3]
)

# Constant 2.0 stored inside the model
two = helper.make_tensor(
    name="two",
    data_type=TensorProto.FLOAT,
    dims=[1],
    vals=[2.0]
)

# y = x * 2
mul_node = helper.make_node(
    "Mul",
    inputs=["x", "two"],
    outputs=["y"]
)

graph = helper.make_graph(
    [mul_node],
    "MultiplyByTwo",
    [input_tensor],
    [output_tensor],
    [two]
)

opset = helper.make_operatorsetid("", 21)

model = helper.make_model(graph, opset_imports=[opset])

model.ir_version = 10

onnx.checker.check_model(model)
onnx.save(model, Path(__file__).resolve().parent / "models" / "model.onnx")

print("Created models/model.onnx")
