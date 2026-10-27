from pathlib import Path
import onnx
from onnx import TensorProto

models_dir = Path(__file__).resolve().parent.parent / "models"
onnx_path = models_dir / Path("yoloe-26n-seg.onnx")

# 1. Check that the ONNX file exists
assert onnx_path.is_file(), "ONNX file not found!"

# 2. Load and check the ONNX model.
model = onnx.load(str(onnx_path))
onnx.checker.check_model(model)

print("ONNX model validation: PASSED")
print("ONNX IR version:", model.ir_version)

for opset in model.opset_import:
    print("Opset:", opset.domain or "ai.onnx", opset.version)


def inspect_tensor(tensor):
    tensor_type = tensor.type.tensor_type

    dtype = TensorProto.DataType.Name(tensor_type.elem_type)

    shape = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(dim.dim_value)
        elif dim.HasField("dim_param"):
            shape.append(dim.dim_param)
        else:
            shape.append("?")

    print("  Name:", tensor.name)
    print("  Shape:", shape)
    print("  Data type:", dtype)


print("\nINPUTS")
for tensor in model.graph.input:
    inspect_tensor(tensor)

print("\nOUTPUTS")
for tensor in model.graph.output:
    inspect_tensor(tensor)

print("\nMETADATA")
for item in model.metadata_props:
    print(f"  {item.key}: {item.value}")
