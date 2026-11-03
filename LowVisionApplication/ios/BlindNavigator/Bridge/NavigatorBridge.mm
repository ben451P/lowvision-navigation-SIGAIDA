#import "NavigatorBridge.h"
#include "../Backend/NavigatorBackend.hpp"

@implementation NavigatorResult
@end

namespace {
// Lock/unlock via RAII, including every early return and C++ exception.
struct BufferLock {
    CVPixelBufferRef buffer;
    bool locked;
    explicit BufferLock(CVPixelBufferRef value) : buffer(value),
        locked(value && CVPixelBufferLockBaseAddress(value, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {}
    ~BufferLock() { if (locked) CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly); }
};
navigator::Plane plane(CVPixelBufferRef b, size_t i) {
    return {CVPixelBufferGetBaseAddressOfPlane(b, i), CVPixelBufferGetWidthOfPlane(b, i),
        CVPixelBufferGetHeightOfPlane(b, i), CVPixelBufferGetBytesPerRowOfPlane(b, i)};
}
navigator::Plane flat(CVPixelBufferRef b) {
    return {CVPixelBufferGetBaseAddress(b), CVPixelBufferGetWidth(b),
        CVPixelBufferGetHeight(b), CVPixelBufferGetBytesPerRow(b)};
}
NavigatorResult *invalid(NSString *message) {
    NavigatorResult *r = [NavigatorResult new];
    r.status = @"invalidFrame"; r.message = message; r.distanceMeters = -1; return r;
}
}

@implementation NavigatorBridge {
    navigator::Backend _backend;
}
- (NavigatorResult *)processFrame:(ARFrame *)frame sessionID:(NSString *)sessionID
                         frameID:(uint64_t)frameID target:(NSString *)target {
    CVPixelBufferRef image = frame.capturedImage;
    BufferLock imageLock(image);
    OSType format = CVPixelBufferGetPixelFormatType(image);
    if (!imageLock.locked || CVPixelBufferGetPlaneCount(image) != 2 ||
        (format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange &&
         format != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange))
        return invalid(@"Unsupported camera format.");
    ARDepthData *depthData = frame.sceneDepth;
    CVPixelBufferRef depth = depthData ? depthData.depthMap : nil;
    CVPixelBufferRef confidence = depthData ? depthData.confidenceMap : nil;
    BufferLock depthLock(depth), confidenceLock(confidence);
    navigator::Frame input;
    input.sessionID = sessionID.UTF8String; input.frameID = frameID;
    input.timestamp = frame.timestamp; input.pixelFormat = format;
    input.y = plane(image, 0); input.cbcr = plane(image, 1);
    if (depthLock.locked && CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32) {
        input.depth = flat(depth);
        if (confidenceLock.locked && CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8)
            input.confidence = flat(confidence);
    }
    matrix_float4x4 pose = frame.camera.transform;
    matrix_float3x3 k = frame.camera.intrinsics;
    // SIMD float3 columns have padding: copy elements, never memcpy the 3x3 matrix.
    for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) input.cameraToWorld[c * 4 + r] = pose.columns[c][r];
    for (int c = 0; c < 3; ++c) for (int r = 0; r < 3; ++r) input.intrinsics[c * 3 + r] = k.columns[c][r];
    input.trackingNormal = frame.camera.trackingState == ARTrackingStateNormal;
    try {
        auto result = _backend.process(input, target.UTF8String);
        NavigatorResult *output = [NavigatorResult new];
        switch (result.status) {
            case navigator::Status::unavailable: output.status = @"unavailable"; break;
            case navigator::Status::searching: output.status = @"searching"; break;
            case navigator::Status::found: output.status = @"found"; break;
            case navigator::Status::hazard: output.status = @"hazard"; break;
            case navigator::Status::invalidFrame: output.status = @"invalidFrame"; break;
        }
        output.message = [NSString stringWithUTF8String:result.message.c_str()] ?: @"No guidance available.";
        output.distanceMeters = result.distanceMeters;
        return output;
    } catch (...) { return invalid(@"Backend failed; stop and restart the session."); }
}
@end
