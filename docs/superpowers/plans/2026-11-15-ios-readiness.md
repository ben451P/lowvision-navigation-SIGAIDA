# iOS Readiness and Delivery Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Stop after this bite for user review. Do not commit or push without a user request.

**Goal:** Deliver a reproducible Windows detection pipeline and an evidence-backed account of remaining iOS build and integration blockers.

**Architecture:** Keep the frozen C++ pipeline and its existing frontend result adapter. Inspect the iOS dependency and integration route without claiming that Windows binaries run on iOS. Document exact remaining work for an Apple build environment.

**Tech Stack:** C++20, CMake, OpenCV, ONNX Runtime, existing Swift/Objective-C++ frontend.

**Spec:** User's agreed deliverable, reproduced below; the user chose the documented-iOS-blockers route while developing on Windows.

## Agreed deliverable

Runnable C++ detection with standardized app-facing outputs, plus an iOS-compatible build **or documented remaining build blockers**. Freeze the current model and classes; pause segmentation development. Work incrementally and explain each completed bite.

## Global Constraints

- Preserve existing uncommitted adapter, CLI, and library-only build work.
- Leave `perception/docs/instance-masks-handoff.md` untouched and uncommitted.
- Use `perception/` as the CMake source; keep generated artifacts under `perception/build/`.
- Do not change the model, labels, preprocessing, confidence threshold, or segmentation behavior.
- Do not add distance, direction, navigation, or hazard algorithms.
- Do not install Apple tools, introduce speculative dependency wrappers, or claim an iOS build passed without running it.
- Official documentation and actual package contents must support dependency recommendations; distinguish proposed commands from executed commands.

## Review Focus

- A documented runtime/package version may differ from the version actually tested on Windows: record both explicitly.
- An iOS package may expose different headers/link targets than our CMake expects: identify this as an actionable integration blocker.
- Windows `.lib`/DLL artifacts cannot establish iOS linking or runtime correctness: label platform evidence explicitly.
- Live camera planes differ from saved BGR images: retain NV12 conversion, stride/range/orientation and borrowed-buffer lifetime as open checks.
- `found` means visual detection and distance remains `-1`: do not imply arrival, spatial localization, or hazard validation.

## Task 1: Inventory the tested pipeline and frontend boundary

**Files:** Read `perception/CMakeLists.txt`, `perception/vcpkg.json`, installed package metadata, `perception/src/{preprocess,detector,app_result}.*`, model manifest, and frontend contract/build files from its recorded Git ref.

**Produces:** Version and interface evidence for `perception/docs/ios-readiness.md`.

- [x] Record actual OpenCV/ONNX Runtime versions, frozen model identity, toolchain and test configuration. Do not copy model binaries into documentation or commits.
- [x] Check the available frontend ref and record its commit; use its actual `Frame`, `Result`, bridge, and Xcode build definitions.
- [x] Summarize existing callable functions, caller-owned session/model lifecycle, result mapping, and remaining connection points. Confirm the pinned header still matches its recorded source.

## Task 2: Research and document the iOS dependency route

**Files:** Create `perception/docs/ios-readiness.md`.

**Consumes:** Task 1's versions and actual build/interface requirements.
**Produces:** A recommended dependency route with official source links and explicit gaps.

- [x] Consult official ONNX Runtime iOS/C++ packaging and build documentation. Check device/simulator architecture coverage, C++ header access, runtime version, and model/operator compatibility considerations.
- [x] Consult official OpenCV iOS packaging/build documentation for required core/imgproc functionality and architecture coverage.
- [x] Compare package discovery/linking with current `find_package` and `onnxruntime::onnxruntime` expectations. Document any required build adapter rather than inventing an unverified configuration.
- [x] Identify requirements for bundled model loading, compatible C++ builds, linking into the existing app, and using one shared frontend contract header.
- [x] Record camera conversion and the unconnected `Backend::process` as integration gaps, separately from package/build blockers. Explain that existing mask reconstruction still runs and phone performance is unmeasured.

## Task 3: Collect final Windows verification evidence

**Files:** Existing tests and build outputs only; record results in `perception/docs/ios-readiness.md`.

- [x] Run `cmake -S perception -B perception/build` with the README's installed x64 toolchain options, then `cmake --build perception/build` and `ctest --test-dir perception/build --output-on-failure`. Record test names/counts, failures, and whether optional real-model parity was enabled.
- [x] Confirm the separate library-only configuration has `SIGAIDA_BUILD_DEMOS=OFF`, `BUILD_TESTING=OFF`, and successfully builds `perception_core`.
- [x] Run the documented sample-image command with `person`; verify `found`, the visual-detection message, unknown distance, and saved annotated output. Keep generated files ignored.
- [x] Report any failure before describing the deliverable as verified. Do not infer iOS accuracy, runtime, or performance from Windows checks.

## Task 4: Publish the repository delivery instructions

**Files:** Update `perception/README.md`; complete `perception/docs/ios-readiness.md`.

**Produces:** A runnable desktop deliverable with specific remaining iOS blockers.

- [x] Add a README link to the readiness report and concise instructions for reproducing the sample result and library-only build.
- [x] For every open blocker, state the missing artifact/action, who or what environment can resolve it, and the check that proves resolution.
- [x] Provide a Mac/iPhone verification sequence: resolve dependency linkage, load and validate the frozen model, infer on the known sample, then validate live camera conversion/lifetime and device runtime/performance. Label all unexecuted steps clearly.
- [x] Check documentation against code, validate local links, and run `git diff --check`. Builds need repeating only if code/configuration changes or evidence is stale.
- [x] Stop and explain what is delivered, what remains blocked, and what the user should review. Leave all changes uncommitted.

## Completion boundary

Done means the existing Windows pipeline is reproducible, the app-result and library boundaries are documented, and each remaining iOS blocker has an evidence-backed next action and acceptance check. It does **not** mean the app builds or detects objects on an iPhone.

## Execution record — November 15, 2026

Completed the inventory, official dependency-source research, Windows verification, and delivery report in perception/docs/ios-readiness.md. Fresh x64 Release build and all four CTests passed; the library-only target built; the known-image app result and annotated image were checked. Frontend ref refreshed at the recorded commit and the pinned header verified byte-for-byte. Independent documentation review found no actionable corrections. Local report/README links and new-document whitespace checked.

Ruling: restore the explicitly tested x64 Ninja cache with manifest installation disabled after finding that the normal cache had reverted to Visual Studio settings. This preserves the installed dependency versions rather than allowing incidental package resolution to alter the verification baseline. No Apple build was run, no frontend/model/inference behavior changed, and nothing was committed or sent to other teams.
