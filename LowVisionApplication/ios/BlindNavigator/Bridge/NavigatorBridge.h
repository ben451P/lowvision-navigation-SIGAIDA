#import <Foundation/Foundation.h>
#import <ARKit/ARKit.h>

NS_ASSUME_NONNULL_BEGIN
/// One recognized object in the current frame, independent of the selected target.
@interface NavigatorSceneObject : NSObject
@property(nonatomic, copy) NSString *category;
@property(nonatomic) double confidence;
@property(nonatomic, copy) NSString *direction; // left, ahead or right
@property(nonatomic) double distanceMeters;     // -1 when depth is unavailable
@property(nonatomic, copy) NSArray<NSNumber *> *world;
@end

@interface NavigatorResult : NSObject
@property(nonatomic, copy) NSString *status;
@property(nonatomic, copy) NSString *targetDirection;
@property(nonatomic, copy) NSString *message;
@property(nonatomic) double distanceMeters;
@property(nonatomic) double doorWidth;
@property(nonatomic, copy) NSArray<NSNumber *> *doorWorld;
@property(nonatomic, copy) NSArray<NSNumber *> *targetWorld;
/// Every recognized object, nearest measured first.
@property(nonatomic, copy) NSArray<NavigatorSceneObject *> *scene;
@end

@interface NavigatorBridge : NSObject
- (NavigatorResult *)configureWithResources:(NSString *)resources database:(NSString *)database encoderIdentity:(NSString *)identity;
- (NSArray<NSString *> *)supportedClasses;
- (void)resetMotion;
- (BOOL)clearMemory:(BOOL)personalOnly error:(NSError * _Nullable * _Nullable)error;
- (nullable NSDictionary<NSString *, id> *)savedStateWithError:(NSError * _Nullable * _Nullable)error;
- (NavigatorResult *)testSample:(NSString *)path;
- (NavigatorResult *)processFrame:(ARFrame *)frame
                       sessionID:(NSString *)sessionID
                         frameID:(uint64_t)frameID
                          target:(NSString *)target
                    personalName:(NSString *)personalName
                      enrollment:(NSInteger)enrollment;
@end
NS_ASSUME_NONNULL_END
