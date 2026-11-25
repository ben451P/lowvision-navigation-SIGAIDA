# SIGAIDA perception

C++20 object detection using OpenCV, ONNX Runtime, and the exported SIGAIDA
YOLOE-26n model. The pipeline prepares an image, runs inference, and returns
boxes, confidence scores, and class IDs. The CLI also saves an annotated image.

Box detection is integrated and checked against Python inference. A separate
webcam preview displays raw frames without loading a model. Live camera detection
uses the same detector for successive frames. The decoder also returns an original-size
binary instance mask per detection; the demos currently still draw boxes and labels.
Mask rendering, distance estimation, and navigation instructions remain future work.
Real-model mask parity and broader detection accuracy evaluation are pending.
The [23-class candidate handoff](docs/expanded-vocabulary.md) records the tested
Windows build, real-photo results, and why the previous model remains the delivery baseline.

The callable [app result adapter](docs/app-result.md) maps filtered detections and a
target class to the frontend's status/message/unknown-distance format. The image
CLI can report this result with an optional target; the live iOS backend is not connected yet.

For the tested dependency versions, Windows verification evidence, and remaining
macOS/iOS build and camera-integration work, see the
[Apple readiness and delivery report](docs/ios-readiness.md). Neither Apple platform
has been verified for this perception pipeline.

Commands below run from the **repository root**. The Windows workflow has been
tested; the Linux examples target x86-64 Ubuntu/Debian and have not been run in
this project. Bash examples refer to Linux, including a Linux environment in WSL.

## When you reopen the project

After completing sections 1–3 once, use this workflow. Opening the project does
not compile C++ files or update the executables in `perception/build/`.

### Windows: rebuild and run

1. Open a PowerShell terminal at the **repository root**, the folder containing
   `perception/`. Prepare that terminal for x64 builds using the commands under
   [Windows terminal setup](#windows-powershell). Repeat terminal setup for each
   new terminal; it is not a reinstall or a CMake configure step.
2. Rebuild after editing C++ files or pulling updated code:

   ```powershell
   cmake --build perception/build
   ```

   Wait for a successful build before continuing. If the build fails, the old
   `.exe` may still exist; running it will not run your latest code. You can also
   run this build command whenever you are unsure: it only rebuilds what changed.
3. After relevant code changes, run the automated checks:

   ```powershell
   ctest --test-dir perception/build --output-on-failure
   ```
4. Start live camera detection:

   ```powershell
   .\perception\build\detect_camera.exe --live perception\models\yoloe-26n-seg.onnx 0
   ```

   `0` selects the default camera. Focus the camera window and press **Q** or
   **Esc**, or close the window, to stop. Append `100` to stop after 100 frames.

If no code changed and you only want to run the existing program, go directly to
step 4 in a regular PowerShell terminal at the repository root. You do not need
to configure, rebuild, rerun tests, export the model, or activate Python each time
you open the project. For image detection and the other camera modes, see
sections 4 and 5.

On Linux, rebuild and test with the same `cmake` and `ctest` commands, then run
`./perception/build/detect_camera --live perception/models/yoloe-26n-seg.onnx 0`.

### When to configure again

Use the full configure command in section 2 on first setup, if `perception/build/`
is missing, after changing dependencies in `vcpkg.json`, or when switching build
tools. For ordinary C++ edits, the build command above is enough; CMake also
regenerates build files when needed after `CMakeLists.txt` changes.

If `--live` only prints usage mentioning `--preview`, check the executable:

```powershell
.\perception\build\detect_camera.exe --help
```

The current executable lists `--preview`, `--once`, and `--live`. If those modes
are missing, rebuild successfully and check that you are running the executable
from this checkout. See section 2 to reset an incorrect CMake configuration.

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

To prepare an ordinary PowerShell terminal (including a terminal inside your
editor), run this once per new terminal. It finds Visual Studio or Build Tools
with the C++ compiler and CMake tools installed, and enables the x64 environment
without changing your current directory:

```powershell
$vsInstall = & "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" `
  -latest -products '*' `
  -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Microsoft.VisualStudio.Component.VC.CMake.Project `
  -property installationPath
if (-not $vsInstall) { throw 'Install the Visual Studio Desktop development with C++ workload first.' }
& "$vsInstall/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
```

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

This is the initial setup step. For later C++ edits, use
`cmake --build perception/build` as shown in the everyday workflow above.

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
command (for example, `cmake --fresh -S perception -B perception/build -G Ninja`
followed by all the `-D` options shown above). This resets CMake's cached settings;
run it from the x64 developer environment and then build again. Use separate
checkouts/build directories for Windows and Linux.

If dependency installation was previously disabled with
`-DVCPKG_MANIFEST_INSTALL=OFF`, add `-DVCPKG_MANIFEST_INSTALL=ON` to the configure
command when updating dependencies so vcpkg installs the updated manifest.

## 3. Obtain and validate the model

The current source requires the 23-class candidate export. Commands in this
guide default to `perception/models/` for `yoloe-26n-seg.onnx` and its matching
`yoloe-26n-seg.manifest.json`. If that directory holds the 15-class baseline,
follow the [candidate handoff](docs/expanded-vocabulary.md) to keep the artifacts
separate and pass the candidate path explicitly. The delivery baseline requires
its earlier C++ build. The [model preparation guide](model-prep/README.md) explains
how to export the model. Generated model files are ignored by Git, and the C++
build uses only local artifacts.

After creating the Python environment from that guide, validate the model:

### Windows (PowerShell)

```powershell
.\perception\model-prep\.venv\Scripts\python.exe perception/model-prep/inspect_onnx.py
```

### Linux (Bash)

```bash
./perception/model-prep/.venv/bin/python perception/model-prep/inspect_onnx.py
```

### Build only the reusable library

Desktop demos are enabled by default. Set `SIGAIDA_BUILD_DEMOS=OFF` to omit
`detect_image`, `detect_camera`, and their camera/window requirements. For a pure
library build, also set `BUILD_TESTING=OFF`:

```powershell
# Use the x64 Developer PowerShell setup above. Keep the normal build intact.
cmake -S perception -B perception/build/core-only -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_TOOLCHAIN_FILE=$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" `
  "-DVCPKG_INSTALLED_DIR=$PWD/perception/vcpkg_installed" `
  -DVCPKG_TARGET_TRIPLET=x64-windows `
  -DSIGAIDA_BUILD_DEMOS=OFF -DBUILD_TESTING=OFF
cmake --build perception/build/core-only
```

This produces `perception/build/core-only/perception_core.lib` on Windows. CMake
requests only OpenCV `core`/`imgproc` and ONNX Runtime for this configuration.
Consumers still need the public headers and matching dependencies; the static
library alone is not a self-contained deployment package.

`SIGAIDA_BUILD_DEMOS` also selects the manifest's `desktop-demos` feature before
vcpkg runs. This follows [vcpkg's feature selection mechanism](https://learn.microsoft.com/en-us/vcpkg/concepts/manifest-mode).
The base manifest retains JPEG/PNG support but no longer requests desktop GUI or
capture features unconditionally. Existing dependency installations can contain
more modules than this build requires.

To keep model-independent tests without desktop demos, leave `BUILD_TESTING=ON`.
Tests additionally require `imgcodecs`. Camera CLI checks and the optional Python
parity check (which exercises both demos) are omitted in that configuration.
Keep the normal desktop build for full real-model parity checks.

The library-only build has been verified on Windows using installed dependencies
(`VCPKG_MANIFEST_INSTALL=OFF` locally). Fresh dependency installation and iOS
compilation are not verified by that check. This option prepares integration; it
does not provide an iOS toolchain, camera conversion, or dependency package.

## 4. Run detection

This section runs `detect_image` on a saved image for repeatable debugging and
regression checks without a webcam. It prints detections and saves an annotated
image. For live camera detection, go directly to section 5.

The CLI takes `<model.onnx> <input-image> <output-image> [target]`. The output directory
must exist. It prints class names/IDs, confidence, and `[x,y,width,height]` boxes
in original-image pixels, and saves green boxes and labels on the image.

Supply an optional target class to also print the app's `status`, `message`, and
`distanceMeters`. For example, append `person` to either command below. Quote
multiword targets, such as `"traffic cone"`. Distance remains `-1` (unknown).
See the [adapter contract](docs/app-result.md) for status meanings and examples.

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

## 5. Run the camera

The build includes OpenCV Video I/O and HighGUI. The manifest enables MSMF camera
capture and Win32 windows on Windows; Linux uses V4L and GTK (not verified here).
Reconfigure with the commands in section 2 after updating the manifest. vcpkg may
need to rebuild OpenCV to add these features.

### Live camera detection

Run continuous detection from the repository root in a desktop session:

```powershell
.\perception\build\detect_camera.exe --live perception\models\yoloe-26n-seg.onnx
# Optional: camera 0, stop after 100 processed frames.
.\perception\build\detect_camera.exe --live perception\models\yoloe-26n-seg.onnx 0 100
```

The model is loaded once, then each frame is captured, preprocessed, detected,
and displayed with boxes and labels. Focus the window and press Esc or Q, or close
the window, to stop. Capture failures stop the program with an error. The optional
frame limit must be positive. A slow detector can make the display update slowly;
no frame-rate target has been established.

The terminal reports average ONNX inference time, loop throughput, and average
capture, preprocessing, detector, and drawing/display/event times every 30 frames
and on normal exit. Inference time covers `session.Run()` only; detector time also
includes input tensor setup and output validation/decoding. Loop FPS
includes capture, preprocessing, inference, decoding, drawing, display, and GUI
event handling; it excludes model and camera startup but includes the first frame.
These are averages since the loop started, not sensor-to-screen latency. Camera
buffering can make frames older than the FPS suggests.

Live-camera manual check (requires a webcam and a desktop session):

1. Run the 100-frame command above. Move a visible target object and check that
   its box and label update with the image; confirm the program stops at 100 frames.
2. Run without a frame limit. Try Q, Esc, and the window close button in separate
   runs, reopening the camera each time. Confirm the final timing summary appears.
3. Let a run continue for several hundred frames. Watch for freezes, increasingly
   stale images, or resource problems, and record the reported FPS and inference time.
4. Run with an unavailable camera index and check for an error and nonzero exit.
   If practical, disconnect a USB webcam during capture and check the outcome.
   Some drivers can block on a read; immediate failure is not guaranteed.
5. Record the computer, build type, camera, actual captured frame dimensions,
   lighting, and visible target classes alongside the measurements. The optional
   PNG from `--once` can be inspected for the captured dimensions.

These manual checks show behavior on your device; they do not establish detection
accuracy for all classes or suitability for navigation.

### Raw camera preview (no inference)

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

### One-frame camera detection

To run the existing detector on one captured frame, provide the validated model:

```powershell
.\perception\build\detect_camera.exe --once perception\models\yoloe-26n-seg.onnx
# Optional camera index follows the model path:
.\perception\build\detect_camera.exe --once perception\models\yoloe-26n-seg.onnx 1
```

The command validates and loads the model, captures one frame, and prints class
names, IDs, confidence, and original-frame `[x,y,width,height]` boxes. Zero
detections is valid. The annotated frame appears in a window; press Esc or Q, or
close the window, to exit. The optional saved frame remains unannotated.
On Linux, use the same arguments with `./perception/build/detect_camera`.

To compare the same frame with the still-image CLI, optionally provide an output
path after the camera index. The output directory must exist:

```powershell
.\perception\build\detect_camera.exe --once perception\models\yoloe-26n-seg.onnx 0 perception\build\camera-frame.png
.\perception\build\detect_image.exe perception\models\yoloe-26n-seg.onnx perception\build\camera-frame.png perception\build\camera-detections.png
```

Both commands print detections for the same unannotated frame. The second also
saves an annotated image. Use PNG to preserve the captured pixels for comparison.

## 6. Run tests

The default `yoloe_contract` test checks preprocessing, box decoding, and synthetic masks without
model files or Python. `camera_preview_cli` checks help and invalid arguments
without opening a camera or a window. The optional parity test also checks that
live mode rejects incompatible model metadata before opening a camera.
Physical-camera checks are manual, as above.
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
