# Instance masks design

Status: authorized for incremental implementation, with a user review checkpoint after each bite. Tasks 1 and 2 are implemented; rendering and real-model mask parity remain pending.

## Intended result

Reconstruct an individual mask for every retained SIGAIDA detection and show translucent instance colors instead of bounding rectangles in the saved-image and camera demos. Keep class/confidence labels and internal boxes. Two detections of the same class must retain separate masks.

## Existing contract and constraints

- C++20, existing OpenCV and ONNX Runtime dependencies; no new runtime dependencies.
- Keep input `images` FP32 `[1,3,640,640]`, `output0` FP32 `[1,300,38]`, and `output1` FP32 `[1,32,160,160]`.
- Each prediction is `[x1,y1,x2,y2,confidence,class_id,32 mask coefficients]`.
- Keep the pinned Ultralytics `8.4.189` metadata and 15-class vocabulary validation.
- Keep strict confidence `> 0.25` by default, model order, existing box reversal/clipping, and no additional NMS.
- Keep centered letterboxing with padding 114 and ties-to-even resized dimensions.
- Validate shapes, finite values, transform bounds, and output ownership before use.
- Follow `perception/.clang-format`; generated builds, models, environments, and images stay out of commits.

## Approaches

1. Always upsample logits to 640 before removing padding: straightforward and exact for stored letterbox geometry, but can use an unnecessary interpolation stage compared with the pinned native-mask reference.
2. Use the pinned native-mask sequence with exact stored geometry: choose a 160, 320, or 640 working resolution so padding/content boundaries fall on integer pixels, remove padding, resize to the original image, threshold, then crop to the box. Recommended for reference agreement and smaller intermediates.
3. Store only a cropped mask plus its image offset: reduces retained memory but adds a new coordinate contract for every consumer. Defer unless measurements justify it.

The plan proposes approach 2. This is an implementation recommendation, not a user-selected choice.

## Data and mask algorithm

- Append `cv::Size resizedSize` to `PreparedImage`, populated from the actual preprocessing resize, rather than recomputing rounded dimensions in the decoder.
- Append `cv::Mat mask` to `Detection`: original-image dimensions, `CV_8UC1`, values 0 or 255. Returned storage must survive destruction of ONNX outputs and decoder temporaries.
- After existing confidence/class/nonempty-box filtering, compute float logits as the detection's 32 coefficients multiplied by the flattened `32 x 25600` prototype tensor.
- Choose the smallest factor `f` in `{1,2,4}` for which `left*f`, `top*f`, `resizedSize.width*f`, and `resizedSize.height*f` are divisible by 4. Upsample the 160-square float logits by `f` using bilinear interpolation, skipping a no-op resize.
- Remove the exact content rectangle `(left*f/4, top*f/4, resizedWidth*f/4, resizedHeight*f/4)`; resize its float logits to `originalSize` using bilinear interpolation.
- Threshold with strict `logit > 0`; zero is background. No sigmoid is needed for a probability threshold of 0.5.
- Restrict foreground to integer pixel coordinates satisfying `x >= x1 && x < x2 && y >= y1 && y < y2` for the restored floating-point box. Integer crop endpoints are clipped `ceil(x1), ceil(y1), ceil(x2), ceil(y2)`. A nonempty floating box can have an empty pixel crop.
- Preserve a retained detection with an all-zero mask. The upstream segmentation predictor filters these out; use its mask utilities directly for parity so this intentional behavior does not change detection counts.
- Process float reconstruction one detection at a time; final storage is one byte per image pixel per retained detection. Record memory and decoder cost before considering ROI storage or further optimization.

The installed model-prep environment was inspected during planning: `ultralytics.__version__` is `8.4.189`; `process_mask_native`, `scale_masks`, and `crop_mask` in its `ultralytics/utils/ops.py` provide the reference for interpolation, padding, threshold, and half-open crop semantics. Recheck the pin when implementing.

## Drawing and consumers

Keep `detect`, `decodeYoloeDetections`, and `drawDetections` signatures. In the shared drawing function, blend a deterministic color derived from detection index at opacity 0.4 only within its mask. Draw all mask fills in model order, then draw labels so later fills do not cover text. Remove bounding rectangle drawing. Empty masks still permit labels. Preview mode stays a raw camera preview.

Do not add mask file export, tracking IDs, depth/navigation behavior, new CLI switches, or contour extraction in this change. Console box reporting can remain useful metadata.

## Acceptance and practical limits

- Model-independent checks prove coefficient indexing, instance separation, exact padding reversal, threshold/crop boundaries, invalid-input rejection, and mask lifetime.
- Python parity checks input tensors, existing boxes/classes/scores, and instance masks on original, landscape, portrait, and odd-padding inputs. Compare masks using the pinned native utility, accounting explicitly for its 0/1 output versus C++ 0/255 output.
- Rendering checks prove original dimensions, background preservation away from labels, distinct instance colors, empty results, and deterministic overlap behavior.
- Saved-image visual inspection and physical camera checks establish alignment and display behavior on exercised inputs. Report existing inference, detector/decode, display, and throughput measurements separately.
- Full-image mask storage scales with detection count and image area. A build or pixel-parity pass establishes implementation consistency, not mask quality across all classes or navigation safety.
