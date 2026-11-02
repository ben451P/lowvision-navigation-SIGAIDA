# SIGAIDA perception

C++20 object detection using OpenCV, ONNX Runtime, and the exported SIGAIDA
YOLOE-26n model. The pipeline prepares an image, runs inference, and returns
boxes, confidence scores, and class IDs. The CLI also saves an annotated image.

Box detection is integrated and checked against Python inference. A separate
webcam preview displays raw frames without loading a model. Live camera inference,
segmentation masks, distance estimation, and navigation instructions remain future
work. Broader accuracy evaluation across the 15 target classes is pending.

Commands below run from the **repository root**. The Windows workflow has been
tested; the Linux examples target x86-64 Ubuntu/Debian and have not been run in
this project. Bash examples refer to Linux, including a Linux environment in WSL.

## 1. Prerequisites

You need a C++20 compiler, CMake 3.20+, Ninja, and vcpkg. Git is assumed available.
CMake uses the repository's vcpkg manifest to install OpenCV and ONNX Runtime;
the first configuration downloads and builds dependencies. Python is needed only
for model preparation/validation and the optional inference comparison.

### Windows (PowerShell)

Install [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/)
or use an existing Visual Studio installation. Select **Desktop development
with C++**, including MSVC x64/x86 tools, a Windows SDK, and **C++ CMake tools
for Windows**. Open **x64 Native Tools Command Prompt for Visual Studio**, then
enter `powershell`, or use a Developer PowerShell configured for x64.

Check `Get-Command cl`, `cmake --version`, and `ninja --version`. If needed,
install [CMake](https://cmake.org/download/) and
[Ninja](https://github.com/ninja-build/ninja/releases) and add them to `PATH`.
If vcpkg is not installed:

```powershell
New-Item -ItemType Directory -Force "$HOME/Developer" | Out-Null
git clone https://github.com/microsoft/vcpkg.git "$HOME/Developer/vcpkg"
& "$HOME/Developer/vcpkg/bootstrap-vcpkg.bat"
```

### Linux (Bash)

Install a C++20-capable GCC or Clang and build tools. For Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build curl zip unzip tar pkg-config \
  autoconf automake libtool
```

Check `c++ --version`, `cmake --version`, and `ninja --version`. Upgrade tools
if your distribution supplies versions too old for C++20 or CMake 3.20.
If vcpkg is not installed:

```bash
mkdir -p "$HOME/Developer"
git clone https://github.com/microsoft/vcpkg.git "$HOME/Developer/vcpkg"
"$HOME/Developer/vcpkg/bootstrap-vcpkg.sh"
```

See the [official vcpkg guide](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started)
for setup details. If you already use vcpkg elsewhere, substitute its path below.

## 2. Configure and build

### Windows (PowerShell, x64 developer environment)

```powershell
cmake -S perception -B perception/build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" `
  -DVCPKG_INSTALLED_DIR="$PWD/perception/vcpkg_installed" `
  -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build perception/build
```

### Linux (Bash, x86-64)

```bash
cmake -S perception -B perception/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" \
  -DVCPKG_INSTALLED_DIR="$PWD/perception/vcpkg_installed" \
  -DVCPKG_TARGET_TRIPLET=x64-linux
cmake --build perception/build
```

Configure on first setup or when changing toolchains. Rebuild after editing C++
code; rerunning an existing executable needs no rebuild. To reset a failed or
incorrect compiler configuration, add `--fresh` (CMake 3.24+) to the full configure
command. Use separate checkouts/build directories for Windows and Linux.

## 3. Obtain and validate the model

Place the matching `yoloe-26n-seg.onnx` and `yoloe-26n-seg.manifest.json` in
`perception/models/`. Obtain them from your team's artifact storage or follow
the [model preparation guide](model-prep/README.md) to export them. These files
are ignored by Git and are not downloaded by the C++ build. Use the current
15-class export; older six-class artifacts are incompatible.

After creating the Python environment from that guide, validate the model:

### Windows (PowerShell)

```powershell
.\perception\model-prep\.venv\Scripts\python.exe perception/model-prep/inspect_onnx.py
```

### Linux (Bash)

```bash
./perception/model-prep/.venv/bin/python perception/model-prep/inspect_onnx.py
```

## 4. Run detection

The CLI takes `<model.onnx> <input-image> <output-image>`. The output directory
must exist. It prints class names/IDs, confidence, and `[x,y,width,height]` boxes
in original-image pixels, and saves green boxes and labels on the image.

### Windows (PowerShell)

```powershell
.\perception\build\detect_image.exe `
  perception\models\yoloe-26n-seg.onnx `
  perception\assets\original.png `
  perception\build\detections.png
Start-Process .\perception\build\detections.png
```

### Linux (Bash)

```bash
./perception/build/detect_image \
  perception/models/yoloe-26n-seg.onnx \
  perception/assets/original.png \
  perception/build/detections.png
# Optional, in a desktop session:
xdg-open perception/build/detections.png
```

## 5. Preview a webcam (no inference)

The build includes OpenCV Video I/O and HighGUI. The manifest enables MSMF camera
capture and Win32 windows on Windows; Linux uses V4L and GTK (not verified here).
Reconfigure with the commands in section 2 after updating the manifest. vcpkg may
need to rebuild OpenCV to add these features.

Run from the repository root in a desktop session:

```powershell
.\perception\build\detect_camera.exe --preview
# Optional: select another camera by its nonnegative integer index.
.\perception\build\detect_camera.exe --preview 1
```

On Linux, use `./perception/build/detect_camera --preview [camera-index]`, omitting
the bracketed argument to use camera 0. `--help` prints usage without opening a
camera. No model or Python environment is needed for preview.

The preview uses the camera's default resolution and displays the captured frame
without resizing its pixels. The window can be resized. With the window focused,
press **Esc**, **Q**, or close the window to exit. The camera is released on exit.
An unavailable camera, failed capture, or empty frame reports an error and exits
with a nonzero status; the prototype does not reconnect automatically.

Manual smoke test:

1. Run preview and confirm that moving objects update in the window.
2. Quit with Q, rerun and quit with Esc, then rerun and close the window.
3. Confirm each run can reopen the camera immediately after the previous exit.
4. Try an unavailable index and confirm a useful error and nonzero exit status.

If capture fails, check Windows camera access for desktop apps, close other apps
using the camera, and try the correct camera index. Capture behavior, including
unplug handling and blocking reads, depends on the camera driver and backend.
The preview does not run detection, draw boxes, record video, or save images.

## 6. Run tests

The default `yoloe_contract` test checks preprocessing and box decoding without
model files or Python. `camera_preview_cli` checks help and invalid arguments
without opening a camera or a window. Physical-camera checks are manual, as above.
Run the same command in **PowerShell or Bash**:

```text
ctest --test-dir perception/build --output-on-failure
```

For the optional real-model C++/Python comparison, first complete section 3 and
install the model-prep Python dependencies. Enable it in the existing build:

### Windows (PowerShell, x64 developer environment)

```powershell
cmake -S perception -B perception/build `
  -DSIGAIDA_TEST_PYTHON="$PWD/perception/model-prep/.venv/Scripts/python.exe"
cmake --build perception/build
ctest --test-dir perception/build --output-on-failure
```

### Linux (Bash)

```bash
cmake -S perception -B perception/build \
  -DSIGAIDA_TEST_PYTHON="$PWD/perception/model-prep/.venv/bin/python"
cmake --build perception/build
ctest --test-dir perception/build --output-on-failure
```

With the optional test enabled, expect three passing tests and zero failures.
Disable it by configuring with `-DSIGAIDA_TEST_PYTHON=`. Passing these tests
checks pipeline consistency on the supplied inputs, not general detector accuracy.

See the [C++ implementation and test details](docs/detector.md) for source-file
roles, preprocessing, decoding, and test tolerances. See the
[model preparation guide](model-prep/README.md) for export settings, labels,
tensor contracts, and Python regression checks.
