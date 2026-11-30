import ARKit
import CoreImage
import Foundation

// Called only on NavigatorModel's serial worker; networking never blocks the UI.
final class CompanionClient {
    private let context = CIContext()
    private let network: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 12
        config.timeoutIntervalForResource = 15
        return URLSession(configuration: config)
    }()

    func request(endpoint: String, token: String, path: String, body: [String: Any]) -> NavigatorResult {
        let result = NavigatorResult()
        result.status = "unavailable"
        result.distanceMeters = -1
        guard let base = URL(string: endpoint), ["http", "https"].contains(base.scheme ?? ""), base.host != nil,
              !token.isEmpty else {
            result.message = "Enter the Mac companion URL and pairing token."
            return result
        }
        do {
            var request = URLRequest(url: base.appendingPathComponent(path))
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
            let semaphore = DispatchSemaphore(value: 0)
            // Access synchronized by the semaphore. This object is local to one request.
            final class Reply: @unchecked Sendable {
                var data: Data?
                var error: Error?
                var code: Int = 0
            }
            let reply = Reply()
            let task = network.dataTask(with: request) { data, response, error in
                reply.data = data; reply.error = error
                reply.code = (response as? HTTPURLResponse)?.statusCode ?? 0
                semaphore.signal()
            }
            task.resume()
            guard semaphore.wait(timeout: .now() + 16) == .success else {
                task.cancel()
                result.message = "Mac companion timed out. Guidance unavailable."
                return result
            }
            if let error = reply.error { throw error }
            guard let data = reply.data,
                  let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                result.message = "Invalid companion response."
                return result
            }
            if reply.code != 200 {
                result.message = json["error"] as? String ?? "Mac companion unavailable."
                return result
            }
            if path != "enroll" {
                guard json["sessionID"] as? String == body["sessionID"] as? String,
                      json["frameID"] as? UInt64 == body["frameID"] as? UInt64 else {
                    result.message = "Mismatched frame response. Guidance unavailable."
                    return result
                }
                guard (json["source"] as? String) == (path == "replay" ? "replay" : path == "sample" ? "sample" : "live") else {
                    result.message = "Companion mode mismatch. Guidance unavailable."
                    return result
                }
            }
            result.status = json["status"] as? String ?? "unavailable"
            result.message = json["message"] as? String ?? "No guidance returned."
            result.distanceMeters = json["distanceMeters"] as? Double ?? -1
        } catch {
            result.message = "Cannot reach Mac companion: \(error.localizedDescription)"
        }
        return result
    }

    func capture(_ frame: ARFrame, sessionID: String, frameID: UInt64, target: String,
                 personalName: String) -> [String: Any]? {
        // Upright JPEG for inference. Server reverses the rotation before depth projection.
        let image = CIImage(cvPixelBuffer: frame.capturedImage).oriented(.right)
        guard let jpeg = context.jpegRepresentation(of: image, colorSpace: CGColorSpaceCreateDeviceRGB(),
                                                   options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.75]) else { return nil }
        let pose = frame.camera.transform
        let k = frame.camera.intrinsics
        var body: [String: Any] = [
            "image": jpeg.base64EncodedString(), "imageRotated": true, "portrait": true,
            "sessionID": sessionID, "frameID": frameID, "timestamp": frame.timestamp,
            "target": target, "personalName": personalName, "trackingNormal": true,
            "cameraToWorld": (0..<4).flatMap { c in (0..<4).map { r in pose[c][r] } },
            "intrinsics": (0..<3).flatMap { c in (0..<3).map { r in k[c][r] } }
        ]
        if let depth = frame.sceneDepth, let confidence = depth.confidenceMap {
            let pixels = depth.depthMap
            CVPixelBufferLockBaseAddress(pixels, .readOnly)
            CVPixelBufferLockBaseAddress(confidence, .readOnly)
            defer {
                CVPixelBufferUnlockBaseAddress(pixels, .readOnly)
                CVPixelBufferUnlockBaseAddress(confidence, .readOnly)
            }
            let w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels)
            if let dp = CVPixelBufferGetBaseAddress(pixels), let cp = CVPixelBufferGetBaseAddress(confidence) {
                var values: [Any] = [], levels: [UInt8] = []
                for y in 0..<h {
                    let row = dp.advanced(by: y * CVPixelBufferGetBytesPerRow(pixels)).assumingMemoryBound(to: Float.self)
                    let crow = cp.advanced(by: y * CVPixelBufferGetBytesPerRow(confidence)).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<w {
                        values.append(row[x].isFinite ? row[x] as Any : NSNull())
                        levels.append(crow[x])
                    }
                }
                body["depth"] = ["width": w, "height": h, "values": values, "confidence": levels]
            }
        }
        return body
    }
}
