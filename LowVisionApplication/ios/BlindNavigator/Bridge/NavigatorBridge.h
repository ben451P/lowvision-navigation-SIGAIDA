#import <Foundation/Foundation.h>
#import <ARKit/ARKit.h>

NS_ASSUME_NONNULL_BEGIN
@interface NavigatorResult : NSObject
@property(nonatomic, copy) NSString *status;
@property(nonatomic, copy) NSString *message;
@property(nonatomic) double distanceMeters;
@end

@interface NavigatorBridge : NSObject
- (NavigatorResult *)processFrame:(ARFrame *)frame
                       sessionID:(NSString *)sessionID
                         frameID:(uint64_t)frameID
                          target:(NSString *)target;
@end
NS_ASSUME_NONNULL_END
