# Perception delivery and Apple integration readiness

Checked November 15, 2026. The Windows perception component is runnable and tested;
the frontend result adapter and library-only build are ready for integration work.
Neither this perception library nor its model has been compiled or run on macOS,
the iOS Simulator, or an iPhone in this work. This delivers the agreed **working
C++ pipeline plus documented remaining iOS blockers** milestone, not an iOS build.

## What other teams can use

- `preprocessRgbChw(const cv::Mat &bgr)` accepts an 8-bit, three-channel BGR image
  and returns owned RGB float32 CHW data plus the actual letterbox geometry.
- `validateYoloeModel(Ort::Session &session)` validates tensor and metadata contracts.
  Call it before inference; the caller creates and owns the environment/session.
- `detect(Ort::Session &, PreparedImage &, float = 0.25f, double * = nullptr)` returns
  `std::vector<Detection>`. Boxes are floating-point `[x,y,width,height]` in the
  original input-image pixels, with class IDs and confidence scores. This export
  is NMS-free; no second NMS is applied. The current decoder still reconstructs
  original-size binary masks, even though app guidance does not use them. Further
  segmentation work is paused; phone latency/memory costs are not measured.
- `makeAppResult(const std::vector<Detection> &, const std::string &target)` returns
  the actual frontend `navigator::Result`: status, message, and distance `-1`.
  `found` means visual detection in this image, not arrival or safe navigation.
  See the [adapter behavior](app-result.md) for supported/missing/invalid targets.
- `perception_core` links OpenCV core/imgproc and ONNX Runtime. Demos/tests add
  their own image-file, window, and camera requirements. See the
  [library-only configuration](../README.md#build-only-the-reusable-library).

The frozen labels, in order, are person, chair, table, door, towel, backpack,
stairs, curb, pole, bicycle, car, crosswalk, trash can, traffic cone, and elevator.
The frontend demo's default `water bottle` is unsupported; use `person` with the
known sample or another supported class with an appropriate image.

## Version and model evidence

- Windows x64 Release, Ninja, MSVC 19.51.36257.0; installed vcpkg packages reused
  with `VCPKG_MANIFEST_INSTALL=OFF`. Fresh dependency installation was not validated.
- C++ OpenCV **4.14.0** and ONNX Runtime **1.23.2**, port revision 1, recorded in
  `perception/vcpkg_installed/vcpkg/status`; C++ headers declare ORT API version 23.
- The Python parity environment and model manifest record ONNX Runtime **1.31.1**.
  It is the reference runtime, not the version linked into our C++ library.
- Model: `perception/models/yoloe-26n-seg.onnx`, SHA-256
  `39c5a5daefd4a301193b7701f38f90c3f0b7f1ff3a07d36009b1af0ba58b051c`.
  Hash rechecked against the local manifest. Exporter: Ultralytics 8.4.189, opset 18,
  static batch 1, input `images` float32 `[1,3,640,640]`, outputs `output0`
  `[1,300,38]` and `output1` `[1,32,160,160]`. Preserve the ONNX file and metadata;
  a different model is not interchangeable merely because it has similar outputs.
- The manifest does not pin a vcpkg baseline. Preserve/record dependency revisions
  when reproducing the build; a fresh installation may resolve different versions.
  Model assets, dependencies, and generated binaries remain outside commits.

## Verification performed here

The normal configure/build passed, followed by all four CTests:

- `camera_preview_cli`: help and invalid arguments, without opening a camera.
- `yoloe_contract`: model-independent preprocessing, box and synthetic mask checks.
- `app_result_contract`: adapter matching, normalization, validation and unknown distance.
- `yoloe_cpp_python_parity`: real-model preprocessing/box/class/score parity on the
  original, landscape and portrait fixtures; repeated inference; real-image app
  results; annotated image output; incompatible-model rejection.

The separate `perception/build/core-only` configuration built `perception_core`
with `SIGAIDA_BUILD_DEMOS=OFF`, `BUILD_TESTING=OFF`. Its target list contains no
demo/test executables. The preceding bite also passed both unit tests with demos
disabled and testing enabled. These are Windows results using installed packages,
not proof that a fresh minimal dependency package or Apple build works.

Run the sample from the repository root after the README's Windows build setup:

```powershell
.\perception\build\detect_image.exe perception\models\yoloe-26n-seg.onnx perception\assets\original.png perception\build\app-detections.png person
ctest --test-dir perception/build --output-on-failure
```

Observed: one person, confidence approximately `0.8575`, box approximately
`[192.305,22.6938,854.192,984.631]`, followed by:

```text
App result:
  status: found
  message: Person detected in the current image.
  distanceMeters: -1
```

The saved image was checked to have the original `1351 x 1008` dimensions and
changed pixels from annotation. Passing these fixtures is not an accuracy study
across all 15 classes. Real-model mask pixel parity, physical-camera behavior,
mobile performance and navigation correctness remain unverified.

The normal build cache had reverted to Visual Studio 2022 settings when this
check began. That configure started dependency resolution; it was interrupted
before continuing the check with the explicit x64 Ninja configuration and
installation disabled. Follow the README's cache-reset procedure if an editor
changes generators; do not treat that failed configure as an Apple incompatibility.

## macOS is not iOS

A native Mac build checks the desktop library against macOS dependencies. An iOS
build uses a different SDK and target. Device and simulator binaries also need
their own compatible slices, even when both use arm64. We expect source reuse
because platform input/output lives outside inference, but have no measured
probability of success and no compatibility guarantee.

The frontend branch was refreshed and inspected at commit
`248b9d9dac0a26de6f177ad0990edadd36e8e992`. Its
[validation report](https://github.com/ben451P/lowvision-navigation-SIGAIDA/blob/248b9d9dac0a26de6f177ad0990edadd36e8e992/LowVisionApplication/docs/VALIDATION.md)
reports a prior direct arm64 iOS compile/link of the frontend scaffold. That is
historical frontend-team evidence, not a test of our model or dependencies. Its
November 3 note records successful project listing after Xcode repairs; a full app
build/run remained unverified. Do not assume the older Xcode plugin error is still
active without checking their machine.

## Recommended dependency route to validate on a Mac

Start with **full ONNX-capable, CPU inference** and the tested C++ dependency
versions. Rebuild all code for the intended Apple target with compatible C++20
settings. Do not copy the Windows `.lib`/DLL files into Xcode. Delay acceleration,
quantization, model conversion and operator stripping until numerical parity works.

ONNX Runtime documents an iOS build requiring a Mac, Xcode, CMake and Python.
Its [v1.23.2 Apple framework builder](https://github.com/microsoft/onnxruntime/blob/v1.23.2/tools/ci_build/github/apple/build_apple_framework.py)
can assemble an XCFramework with separate device arm64 and simulator arm64/x86_64
builds. The [public-header list](https://github.com/microsoft/onnxruntime/blob/v1.23.2/cmake/onnxruntime.cmake)
includes the C/C++ API headers. Inspect the produced package for the matching
`onnxruntime_cxx_api.h`, inline/companion headers and native symbols before adopting
it. The [full example settings](https://github.com/microsoft/onnxruntime/blob/v1.23.2/tools/ci_build/github/apple/default_full_apple_framework_build_settings.json)
also enable CoreML/XNNPACK and macOS builds; they are not a ready-made CPU-only
project configuration. Prepare target-specific settings on the Mac and keep CPU
session options for initial parity. See the [official iOS build instructions](https://onnxruntime.ai/docs/build/ios.html).

Do not substitute an arbitrary mobile-minimal runtime: the
[custom-build documentation](https://onnxruntime.ai/docs/build/custom.html#minimal-build)
states that the basic minimal build does not load ONNX-format models. Our frozen
artifact is ONNX and the validator needs metadata. Session creation, metadata
validation and inference with this exact file are required acceptance checks.

OpenCV 4.14.0 supplies an [Apple XCFramework builder](https://github.com/opencv/opencv/blob/4.14.0/platforms/apple/build_xcframework.py)
and [iOS framework builder](https://github.com/opencv/opencv/blob/4.14.0/platforms/ios/build_framework.py).
Specify the desired device/simulator architectures explicitly and align the
deployment target with the frontend's iOS 17 minimum. The core only needs
core/imgproc; file-based Apple tests additionally need imgcodecs. The older
[iOS tutorial](https://docs.opencv.org/4.13.0/d5/da3/tutorial_ios_install.html)
warns that it may be obsolete, so use the pinned scripts' current options rather
than copying its legacy architecture defaults. No framework build was run here.

An official prebuilt package is an alternative if the Apple integrator verifies
its exact version, architectures, headers and link requirements. vcpkg is another
possible Apple dependency route, but neither its Apple ports nor a fresh Apple
manifest install were exercised here. Their existence is not project validation.

## Remaining blockers and resolution checks

1. **Apple dependency artifacts and build wiring.** Suggested owner: perception
   with the iOS integrator on a Mac. Current CMake expects OpenCV component targets,
   `find_package(onnxruntime CONFIG)`, and `onnxruntime::onnxruntime`. An XCFramework
   does not automatically supply that project configuration. Supply an Apple
   package/import-target adapter or compile the shared C++ sources directly in
   Xcode with the appropriate frameworks. Headers alone are insufficient.
   **Resolved when:** the intended device and simulator targets compile and link
   our actual three core source files and a sample caller against the selected
   dependencies, without Windows libraries or desktop camera/window requirements.

2. **Model distribution, resource loading and session lifecycle.** Suggested owner:
   perception + iOS integrator. Obtain the validated local ONNX/manifest through
   the team's artifact route or reproduce it with model-prep instructions. Add
   the model to app resources and resolve its bundle path; do not assume a desktop
   relative path. Keep `Ort::Env` alive through the session, reuse the session on
   the serial worker, and validate the model before accepting frames.
   **Resolved when:** the app loads the hash-verified model, passes
   `validateYoloeModel`, and runs the known sample without missing-kernel or metadata
   errors on the selected runtime. Record the runtime/package versions used.

3. **Frontend call and shared contract.** Suggested owner: perception + iOS
   integrator. The actual connection point is
   [Backend::process](https://github.com/ben451P/lowvision-navigation-SIGAIDA/blob/248b9d9dac0a26de6f177ad0990edadd36e8e992/LowVisionApplication/ios/BlindNavigator/Backend/NavigatorBackend.cpp),
   which still returns unavailable. Neither Xcode nor `scripts/compile_ios.sh`
   includes our perception sources/dependencies yet. Use one shared copy of
   `NavigatorBackend.hpp`; our pinned snapshot matches its source exactly.
   **Resolved when:** a known image reaches our functions through the app and its
   real result reaches Swift. Keep scripted demo mode distinct; handle unsupported
   targets explicitly. Combine hazard guidance with priority when that team connects.

4. **Camera conversion and ownership.** Suggested owner: perception, coordinating
   metadata with iOS. The [frame contract](https://github.com/ben451P/lowvision-navigation-SIGAIDA/blob/248b9d9dac0a26de6f177ad0990edadd36e8e992/LowVisionApplication/docs/FRAME_CONTRACT.md)
   supplies borrowed, native-orientation NV12 planes, byte strides, and full/video
   range. It does not currently pass color-matrix/transfer metadata. Specify and
   verify the color conversion (request metadata if needed), produce BGR, and
   apply our existing RGB/letterbox preprocessing exactly once. Agree native image
   orientation with spatial consumers; preserve or explicitly transform coordinates
   and intrinsics together. Read borrowed buffers only during the synchronous call.
   **Resolved when:** padded-stride, range and orientation fixtures agree with
   known image colors/positions, no buffer pointer survives unlock, and real
   iPhone captures produce correctly aligned detections.

5. **Apple runtime and device acceptance.** Suggested owner: iOS integrator with
   perception support. The frontend submits at most 5 Hz with one call in flight
   and rejects results older than two seconds; these are policies, not measured
   detector performance. Existing mask reconstruction can add memory/latency cost.
   **Resolved when:** record iPhone model, OS, dependency versions, peak memory,
   end-to-end latency and sustained behavior; verify Stop/restart, tracking loss,
   missing depth, stale-result suppression and unknown distance. Agree performance
   acceptance criteria with the team; no navigation safety or FPS claim is made.

## Suggested Apple verification order — not executed here

1. On a Mac, record Xcode/SDK versions and confirm the existing frontend project
   builds. A separate native macOS core build is useful but optional; it cannot
   substitute for the next device/simulator checks.
2. Resolve blocker 1 and link the perception sources for the chosen iOS targets.
   Keep demos/testing targets disabled in a library-only CMake integration.
3. Resolve blocker 2 and run `original.png` through the actual Apple runtime.
   Compare preprocessing, classes/scores/boxes to the reference. Existing Windows
   tolerances are input error < `1e-7`, confidence `2e-4`, box `0.2` pixels, exact
   class IDs; investigate platform numerical differences rather than silently
   loosening tolerances. Confirm app fields and unknown distance.
4. Connect blocker 3. After wiring, the frontend's documented `xcodebuild` command
   is a packaging check; its current direct compile script must also be updated
   if retained. Project listing or compiling the old placeholder is insufficient.
5. Resolve blocker 4 on a physical iPhone, then record blocker 5's runtime checks.
   Spatial/depth transformations, distance and hazard algorithms stay with their
   respective teams and require their own validation.

The readiness report is the current delivery boundary. It identifies remaining
programming and verification work; it does not transfer all perception work to
the frontend team or guarantee that either Apple platform will build unchanged.
