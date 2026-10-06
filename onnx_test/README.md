# C++ perception setup

C++20 demos built by one CMake project:
- `opencv_demo`: load an image, convert it to grayscale, and save it.
- `onnx_test`: run the included multiply-by-two model and verify `[2, 4, 6]`.

## Prerequisites

Use a C++20 compiler (Clang/AppleClang preferred), CMake 3.20+, Ninja, and vcpkg.
On macOS, install command-line developer tools with `xcode-select --install`
if needed, then install build helpers:

```sh
brew install cmake ninja pkg-config
```

If vcpkg is not installed yet:

```sh
mkdir -p "$HOME/Developer"
git clone https://github.com/microsoft/vcpkg.git "$HOME/Developer/vcpkg"
"$HOME/Developer/vcpkg/bootstrap-vcpkg.sh" -disableMetrics
```

The manifest lists OpenCV with JPEG/PNG support and ONNX Runtime. CMake installs
these through vcpkg. The first ONNX source build can take several minutes;
later builds reuse the installed libraries.

## Build and test

Run from the repository root:

```sh
cmake -S onnx_test -B onnx_test/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" \
  -DVCPKG_INSTALLED_DIR="$PWD/onnx_test/vcpkg_installed"
cmake --build onnx_test/build
ctest --test-dir onnx_test/build --output-on-failure
```

Adjust the toolchain path if your vcpkg installation is elsewhere. These shell
commands are for macOS/Linux. Windows needs appropriate shell syntax, a compiler,
and its vcpkg toolchain path. Tested on Apple Silicon with AppleClang 21,
OpenCV 4.14.0 and ONNX Runtime 1.23.2; other platforms are unverified.

To build only your OpenCV executable:

```sh
cmake --build onnx_test/build --target opencv_demo
```

Configure with `-DBUILD_ONNX_TEST=OFF` to exclude the ONNX executable and test.
The shared manifest still installs ONNX Runtime.

## Run

```sh
./onnx_test/build/opencv_demo onnx_test/assets/sample.ppm onnx_test/build/grayscale.png
./onnx_test/build/onnx_test onnx_test/models/model.onnx
```

The 3x2 sample contains red, green, blue, white, black, and gray pixels. Replace
its path with your own JPEG or PNG to process a real image. The output directory
must exist; quote paths containing spaces. No GUI is needed. Invalid arguments,
unreadable input and output-writing failures produce a nonzero exit code.

The ONNX model path is an explicit argument, converted with std::filesystem::path
for Mac/Windows compatibility. The model uses opset 21 and IR 10 to work with the
installed runtime; it still computes `y = x * 2`. Optional regeneration requires
the Python `onnx` package in a virtual environment, then:

```sh
python onnx_test/create_model.py
```

Python is not required to run either executable.

## Tests and source control

CTest verifies conversion, image dimensions, single-channel output, expected
pixel values, missing input, missing arguments, invalid output format, and ONNX
inference. Build outputs and vcpkg_installed are ignored by Git. Commit the
manifest, code, sample, model, tests, and instructions.

Format using the included clang-format configuration:

```sh
clang-format -i onnx_test/src/*.cpp onnx_test/tests/*.cpp
```

Save editor changes before building; CMake reads files from disk.

## Known dependency diagnostics

The installed vcpkg ONNX/ONNX Runtime combination prints duplicate schema
registration diagnostics during startup. The inference result is still correct
and its test passes. The vcpkg port warns that ONNX should be built with
`ONNX_DISABLE_STATIC_REGISTRATION=ON`; a future dependency configuration update
should address this. The OpenCV executable is independent of ONNX Runtime.
Apple's linker also reports duplicate OpenCV libraries from the package's link
list; these did not prevent building or running the image demo.
