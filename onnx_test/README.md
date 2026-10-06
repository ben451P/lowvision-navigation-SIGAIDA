# C++ perception setup

C++20 demos built by one CMake project:
- `opencv_demo`: save a grayscale image, or run a tiny image-to-image ONNX model.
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

If on Windows, do this for the last command instead:

```sh
& "$HOME/Developer/vcpkg/bootstrap-vcpkg.sh" -disableMetrics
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
./onnx_test/build/opencv_demo onnx_test/assets/sample.ppm onnx_test/build/darkened.png onnx_test/models/darken_image.onnx
./onnx_test/build/onnx_test onnx_test/models/model.onnx
```

The second command runs the image demo. Its model multiplies a float image by
`0.5`: image → `cv::Mat` → resize to 32x32, BGR-to-RGB, `/255`, HWC-to-CHW
preprocessing → `[1,3,32,32]` ONNX tensor → inference → output tensor →
CHW-to-HWC, RGB-to-BGR `cv::Mat` → saved color image. The original two-argument
command still saves a grayscale image. The tiny image model is separate from the
`[3]` multiply-by-two model used by `onnx_test`.

The 3x2 sample contains red, green, blue, white, black, and gray pixels. Replace
its path with your own JPEG or PNG to process a real image. The output directory
must exist; quote paths containing spaces. No GUI is needed. Invalid arguments,
unreadable input and output-writing failures produce a nonzero exit code.

ONNX model paths are explicit arguments, converted with std::filesystem::path
for Mac/Windows compatibility. Both models use opset 21 and IR 10. The original
`model.onnx` still computes `y = x * 2`. Optional regeneration requires
the Python `onnx` package in a virtual environment, then:

```sh
python onnx_test/create_model.py
```

Python is not required to run either executable.

## Tests and source control

CTest verifies conversion, image dimensions, single-channel output, expected
pixel values, the image model's half-brightness output, missing input, missing
arguments, invalid output format, and ONNX inference. Build outputs and
vcpkg_installed are ignored by Git. Commit the manifest, code, sample, models,
tests, and instructions.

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
should address this. The two-argument grayscale mode does not run inference.
Apple's linker also reports duplicate OpenCV libraries from the package's link
list; these did not prevent building or running the image demo.
