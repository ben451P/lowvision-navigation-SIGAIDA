#import "NavigatorBridge.h"
#include "../Backend/NavigatorBackend.hpp"
#import <CoreImage/CoreImage.h>
#include <fstream>
#include <iterator>
#include <vector>

@implementation NavigatorSceneObject
- (instancetype)init {
    if ((self = [super init])) { _category = @""; _direction = @""; _distanceMeters = -1; _world = @[]; }
    return self;
}
@end

@implementation NavigatorResult
- (instancetype)init {
    if ((self = [super init])) { _targetDirection = @""; _doorWorld = @[]; _targetWorld = @[]; _scene = @[]; }
    return self;
}
@end

namespace {
// Lock/unlock via RAII, including every early return and C++ exception.
struct BufferLock {
    CVPixelBufferRef buffer;
    bool locked;
    explicit BufferLock(CVPixelBufferRef value)
        : buffer(value),
          locked(value && CVPixelBufferLockBaseAddress(value, kCVPixelBufferLock_ReadOnly) ==
                              kCVReturnSuccess) {}
    ~BufferLock() {
        if (locked)
            CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
    }
};
navigator::Plane plane(CVPixelBufferRef b, size_t i) {
    return {CVPixelBufferGetBaseAddressOfPlane(b, i), CVPixelBufferGetWidthOfPlane(b, i),
            CVPixelBufferGetHeightOfPlane(b, i), CVPixelBufferGetBytesPerRowOfPlane(b, i)};
}
navigator::Plane flat(CVPixelBufferRef b) {
    return {CVPixelBufferGetBaseAddress(b), CVPixelBufferGetWidth(b), CVPixelBufferGetHeight(b),
            CVPixelBufferGetBytesPerRow(b)};
}
NavigatorResult *invalid(NSString *message) {
    NavigatorResult *r = [NavigatorResult new];
    r.status = @"invalidFrame";
    r.message = message;
    r.distanceMeters = -1;
    return r;
}
} // namespace

namespace {
NavigatorResult *convert(const navigator::Result &result) {
    NavigatorResult *output = [NavigatorResult new];
    switch (result.status) {
    case navigator::Status::readyToEnroll:
        output.status = @"readyToEnroll";
        break;
    case navigator::Status::enrollmentPending:
        output.status = @"enrollmentPending";
        break;
    case navigator::Status::enrolled:
        output.status = @"enrolled";
        break;
    case navigator::Status::unavailable:
        output.status = @"unavailable";
        break;
    case navigator::Status::searching:
        output.status = @"searching";
        break;
    case navigator::Status::found:
        output.status = @"found";
        break;
    case navigator::Status::hazard:
        output.status = @"hazard";
        break;
    case navigator::Status::invalidFrame:
        output.status = @"invalidFrame";
        break;
    }
    output.message =
        [NSString stringWithUTF8String:result.message.c_str()] ?: @"No guidance available.";
    output.targetDirection = [NSString stringWithUTF8String:result.targetDirection.c_str()] ?: @"";
    output.distanceMeters = result.distanceMeters;
    NSMutableArray *door = [NSMutableArray new];
    for (double coordinate : result.doorWorld) [door addObject:@(coordinate)];
    output.doorWorld = door;
    output.doorWidth = result.doorWidth;
    NSMutableArray *target = [NSMutableArray new];
    for (double coordinate : result.targetWorld) [target addObject:@(coordinate)];
    output.targetWorld = target;
    NSMutableArray *scene = [NSMutableArray new];
    for (const auto &object : result.scene) {
        NavigatorSceneObject *item = [NavigatorSceneObject new];
        item.category = [NSString stringWithUTF8String:object.category.c_str()] ?: @"object";
        item.confidence = object.confidence;
        item.direction = [NSString stringWithUTF8String:object.direction.c_str()] ?: @"";
        item.distanceMeters = object.distanceMeters;
        NSMutableArray *world = [NSMutableArray new];
        for (double coordinate : object.world) [world addObject:@(coordinate)];
        item.world = world;
        [scene addObject:item];
    }
    output.scene = scene;
    return output;
}
NavigatorResult *failed(const char *error) {
    NavigatorResult *result = [NavigatorResult new];
    result.status = @"unavailable";
    result.message = [NSString stringWithUTF8String:error] ?: @"On-device processing failed.";
    result.distanceMeters = -1;
    return result;
}
} // namespace
@implementation NavigatorBridge {
    navigator::Backend _backend;
    CIContext *_context;
}
- (NavigatorResult *)configureWithResources:(NSString *)resources
                                   database:(NSString *)database
                            encoderIdentity:(NSString *)identity {
    try {
        auto file = [&](NSString *name) {
            return std::string([resources stringByAppendingPathComponent:name].UTF8String);
        };
        std::ifstream stream(file(@"schema.sql"));
        if (!stream)
            return failed("Bundled spatial schema is missing.");
        std::string schema((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
        _backend.configure(file(@"yoloe-26n-seg.onnx"), file(@"personal_encoder.onnx"),
                           identity.UTF8String, database.UTF8String, schema);
        _context = [CIContext contextWithOptions:@{kCIContextCacheIntermediates : @NO}];
        return convert(
            {navigator::Status::searching, "On-device models ready. No Mac connection needed."});
    } catch (const std::exception &e) {
        return failed(e.what());
    }
}
- (BOOL)clearMemory:(BOOL)personalOnly error:(NSError **)error {
    try {
        _backend.clearMemory(personalOnly);
        return YES;
    } catch (const std::exception &e) {
        if (error) *error = [NSError errorWithDomain:@"Memory" code:1 userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithUTF8String:e.what()]}];
        return NO;
    }
}
- (void)resetMotion { _backend.resetMotion(); }
- (NSArray<NSString *> *)supportedClasses {
    NSMutableArray *result = [NSMutableArray new];
    for (const auto &name : _backend.classes())
        [result addObject:[NSString stringWithUTF8String:name.c_str()]];
    return result;
}
- (NSDictionary<NSString *, id> *)savedStateWithError:(NSError **)error {
    try {
        NSMutableArray *items = [NSMutableArray new], *locations = [NSMutableArray new];
        auto str = [](const std::string &s) { return [NSString stringWithUTF8String:s.c_str()]; };
        for (const auto &i : _backend.savedItems())
            [items addObject:@{@"name":str(i.name), @"category":str(i.category), @"views":@(i.views), @"negatives":@(i.negatives)}];
        for (const auto &p : _backend.savedLocations())
            [locations addObject:@{@"room":str(p.room), @"identity":str(p.identity), @"category":str(p.category), @"personal":str(p.personal), @"seen":@(p.seen),@"x":@(p.x),@"y":@(p.y),@"z":@(p.z)}];
        return @{@"items":items,@"locations":locations};
    } catch (const std::exception &e) {
        if (error) *error = [NSError errorWithDomain:@"SavedItems" code:1 userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithUTF8String:e.what()]}];
        return nil;
    }
}
- (NavigatorResult *)testSample:(NSString *)path {
    try {
        return convert(_backend.sample(path.UTF8String));
    } catch (const std::exception &e) {
        return failed(e.what());
    }
}
- (NavigatorResult *)processFrame:(ARFrame *)frame
                        sessionID:(NSString *)sessionID
                          frameID:(uint64_t)frameID
                           target:(NSString *)target
                     personalName:(NSString *)personalName
                       enrollment:(NSInteger)enrollment {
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
    input.sessionID = sessionID.UTF8String;
    input.frameID = frameID;
    input.timestamp = frame.timestamp;
    input.wallTime = NSDate.date.timeIntervalSince1970;
    input.pixelFormat = format;
    input.y = plane(image, 0);
    input.cbcr = plane(image, 1);
    if (depthLock.locked &&
        CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32) {
        input.depth = flat(depth);
        if (confidenceLock.locked &&
            CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8)
            input.confidence = flat(confidence);
    }
    matrix_float4x4 pose = frame.camera.transform;
    matrix_float3x3 k = frame.camera.intrinsics;
    // SIMD float3 columns have padding: copy elements, never memcpy the 3x3 matrix.
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            input.cameraToWorld[c * 4 + r] = pose.columns[c][r];
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
            input.intrinsics[c * 3 + r] = k.columns[c][r];
    input.trackingNormal = frame.camera.trackingState == ARTrackingStateNormal;
    try {
        // Core Image honors the camera's color attachments and full/video range.
        // EXIF 6 is the clockwise rotation used by the existing companion path.
        CIImage *upright = [[CIImage imageWithCVPixelBuffer:image] imageByApplyingOrientation:6];
        const size_t width = input.y.height, height = input.y.width;
        std::vector<std::uint8_t> pixels(width * height * 4);
        CGColorSpaceRef color = CGColorSpaceCreateDeviceRGB();
        [_context render:upright
                toBitmap:pixels.data()
                rowBytes:width * 4
                  bounds:CGRectMake(0, 0, width, height)
                  format:kCIFormatBGRA8
              colorSpace:color];
        CGColorSpaceRelease(color);
        input.bgra = {pixels.data(), width, height, width * 4};
        auto result =
            _backend.process(input, target.UTF8String, personalName.UTF8String, int(enrollment));
        return convert(result);
    } catch (const std::exception &e) {
        return failed(e.what());
    } catch (...) {
        return failed("On-device processing failed; stop and restart.");
    }
}
@end
