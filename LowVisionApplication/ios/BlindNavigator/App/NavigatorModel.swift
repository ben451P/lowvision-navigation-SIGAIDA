import ARKit
import AVFoundation
import SwiftUI
import CryptoKit

struct SavedPersonalItem: Identifiable {
    var id: String { name }
    let name: String
    let category: String
    let views: Int
    let negatives: Int
}
struct RememberedLocation: Identifiable {
    var id: String { room + "|" + identity }
    let room: String
    let identity: String
    let category: String
    let personal: String
    let seen: Date
    let point: MapPoint
    var label: String { personal.isEmpty ? category : personal }
}
struct SavedRoom: Codable, Identifiable {
    let id: String
    let name: String
    let map: Data
}

/// Saved accessibility and feedback preferences.
private enum Pref {
    static let speech = "pref.speechEnabled"
    static let haptics = "pref.hapticsEnabled"
    static let sound = "pref.soundCues"
    static let proximity = "pref.proximityCues"
    static let speed = "pref.speechSpeed"
    static let unit = "pref.distanceUnit"
    static let camera = "pref.cameraPreview"
    static let target = "pref.target"
    static let personal = "pref.personalName"
    static let mode = "pref.mode"
    static let autoDescribe = "pref.autoDescribe"
}

/// Describe: say what is in view, no target needed. Find: guide to one chosen object.
enum NavigatorMode: String {
    case describe, find
}

// ARSession callbacks and published state use the main queue. Only the synchronous
// native pipeline runs on worker; at most one ARFrame is retained for processing.
final class NavigatorModel: NSObject, ObservableObject, ARSessionDelegate {
    private static var instance: NavigatorModel?
    /// One model for the app and its Siri shortcuts. Creating it starts loading the models.
    static var shared: NavigatorModel {
        if let instance { return instance }
        let model = NavigatorModel()
        instance = model
        return model
    }
    /// The model if the app is already running; shortcuts that only report state use this.
    static var existing: NavigatorModel? { instance }

    @Published var world = WorldMemory()
    @Published var routeStatus = "Nearby finding is ready. Geometry is learned in the background."
    @Published var doorStatus = "No measured door in view."
    @Published var clearingCache = false
    private var worldNavigator = WorldNavigator()
    private var nearbySearch = NearbySearch()
    private var targetLock = SearchTargetLock()
    private var lockedNavigator = WorldNavigator()
    private var routeWaypoint: MapPoint?
    private var routeArrived = false
    private var roomSearch = GenericRoomSearch()
    @Published var roomSearchStatus = "Room coverage has not started."
    var isPersonalSearch: Bool { !personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    private var recovery = RelocalizationRecovery()
    private var wallProximity = WallProximity()
    private var wallWarning: String?
    private var freshAfterRecovery = false
    @Published var waitingForRelocalization = false
    private var motionWasNormal = false
    private var lastWorldWrite = Date.distantPast
    private var lastGeometryUpdate = Date.distantPast
    @Published var savedItems: [SavedPersonalItem] = []
    @Published var savedLocations: [RememberedLocation] = []
    @Published var rooms: [SavedRoom] = []
    private var creatingNewEnvironment = false
    @Published var selectedRoomID = "" {
        didSet {
            if !selectedRoomID.isEmpty { creatingNewEnvironment = false }
            else if !oldValue.isEmpty { creatingNewEnvironment = true }
        }
    }
    @Published var roomName = ""
    @Published var memoryStatus = "Saved surroundings are restored automatically when possible."
    @Published var savingRoom = false
    private var lastMapSave = Date.distantPast
    private var lastListRefresh = Date.distantPast
    private var refreshingSavedState = false
    private var activeRoomName = ""
    private var roomDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("rooms", isDirectory: true)
    }
    @Published var backendReady = false
    @Published var supportedClasses: [String] = []
    @Published var personalName = "" {
        didSet {
            if personalName != oldValue { enrollmentMessage = "" }
            UserDefaults.standard.set(personalName, forKey: Pref.personal)
        }
    }
    @Published var demoMode = false
    @Published var target = "person" { didSet { UserDefaults.standard.set(target, forKey: Pref.target) } }
    // Finding is hands-free, so the screen must not auto-lock and stop the camera.
    @Published var running = false { didSet { UIApplication.shared.isIdleTimerDisabled = running } }
    @Published var starting = false
    @Published var mode = NavigatorMode.describe {
        didSet { UserDefaults.standard.set(mode.rawValue, forKey: Pref.mode) }
    }
    /// Describe mode speaks new objects by itself; off, it speaks only hazards and on request.
    @Published var autoDescribe = true {
        didSet { UserDefaults.standard.set(autoDescribe, forKey: Pref.autoDescribe) }
    }
    /// Objects in the latest result, nearest first.
    @Published var scene: [SceneItem] = []
    @Published var message = "Press Start to hear what is around you."
    @Published var tracking = "Stopped"
    @Published var diagnostics = "No frames captured"
    @Published var needsSettings = false
    @Published var speechEnabled = true {
        didSet {
            feedback.speechEnabled = speechEnabled
            if !speechEnabled { feedback.stop() }
            UserDefaults.standard.set(speechEnabled, forKey: Pref.speech)
        }
    }
    @Published var hapticsEnabled = true {
        didSet { feedback.hapticsEnabled = hapticsEnabled; UserDefaults.standard.set(hapticsEnabled, forKey: Pref.haptics) }
    }
    let supportsHaptics = Feedback.supportsHaptics
    @Published var soundCuesEnabled = !Feedback.supportsHaptics {
        didSet { feedback.soundCuesEnabled = soundCuesEnabled; UserDefaults.standard.set(soundCuesEnabled, forKey: Pref.sound) }
    }
    @Published var proximityEnabled = true {
        didSet { feedback.proximityEnabled = proximityEnabled; UserDefaults.standard.set(proximityEnabled, forKey: Pref.proximity) }
    }
    @Published var speechSpeed = SpeechSpeed.normal {
        didSet { feedback.speechRate = speechSpeed.rate; UserDefaults.standard.set(speechSpeed.rawValue, forKey: Pref.speed) }
    }
    @Published var distanceUnit = DistanceUnit.localeDefault {
        didSet { feedback.distanceUnit = distanceUnit; UserDefaults.standard.set(distanceUnit.rawValue, forKey: Pref.unit) }
    }
    @Published var showCameraPreview = true {
        didSet { UserDefaults.standard.set(showCameraPreview, forKey: Pref.camera) }
    }
    /// A Siri or shortcut request waiting for the models and an active, visible app.
    private enum Request {
        case describe, startLast, find(String)
    }
    private var pendingRequest: Request?
    private var activeObserver: NSObjectProtocol?
    private var restoredPersonalName: String?
    private var narrator = SceneNarrator()
    private var statusAnnouncer = StatusAnnouncer()
    private var trackingStatusActive = false
    private var abnormalSince: Double?
    /// Tracking has been poor for several seconds: offer a restart.
    @Published var trackingTrouble = false
    /// The short spoken form of the current find-mode guidance, for Repeat.
    private var spokenGuidance = ""
    func testFeedbackCue() { feedback.testCue() }
    func testVoice() { feedback.say("This is how guidance will sound. Chair ahead, 2 meters.") }
    let session = ARSession()
    private let backend = NavigatorBridge()
    @Published private(set) var enrollNextFrame = 0
    @Published var enrollmentMessage = ""
    @Published var cameraAspectRatio: CGFloat = 3.0 / 4.0
    private var enrollmentRequest = UUID()
    private var enrollmentDeadline = 0.0
    var personalViewCount: Int {
        savedItems.first { $0.name == personalName.trimmingCharacters(in: .whitespacesAndNewlines) }?.views ?? 0
    }
    private let worker = DispatchQueue(label: "org.sigaida.ios.backend", qos: .userInitiated)
    private let feedback = Feedback()
    private var generation = UUID()
    private var sessionID = UUID().uuidString
    private var frameID: UInt64 = 0
    private var busy = false
    private var lastSubmitted: TimeInterval = 0
    private var lastFrameAt = Date.distantPast
    private var lastResultAt = Date.distantPast
    private var watchdog: Timer?
    private var demoStep = 0

    override init() {
        super.init()
        // Property observers do not run during init, so apply saved preferences explicitly.
        let defaults = UserDefaults.standard
        if let value = defaults.object(forKey: Pref.speech) as? Bool { speechEnabled = value }
        if let value = defaults.object(forKey: Pref.haptics) as? Bool { hapticsEnabled = value }
        if let value = defaults.object(forKey: Pref.sound) as? Bool { soundCuesEnabled = value }
        if let value = defaults.object(forKey: Pref.proximity) as? Bool { proximityEnabled = value }
        if let value = defaults.object(forKey: Pref.speed) as? Int, let speed = SpeechSpeed(rawValue: value) { speechSpeed = speed }
        if let value = defaults.string(forKey: Pref.unit), let unit = DistanceUnit(rawValue: value) { distanceUnit = unit }
        if let value = defaults.object(forKey: Pref.camera) as? Bool { showCameraPreview = value }
        if let value = defaults.string(forKey: Pref.mode), let saved = NavigatorMode(rawValue: value) { mode = saved }
        if let value = defaults.object(forKey: Pref.autoDescribe) as? Bool { autoDescribe = value }
        if let value = defaults.string(forKey: Pref.target), !value.isEmpty { target = value }
        if let value = defaults.string(forKey: Pref.personal), !value.isEmpty {
            personalName = value
            restoredPersonalName = value
        }
        feedback.speechEnabled = speechEnabled
        feedback.hapticsEnabled = hapticsEnabled
        feedback.soundCuesEnabled = soundCuesEnabled
        feedback.proximityEnabled = proximityEnabled
        feedback.speechRate = speechSpeed.rate
        feedback.distanceUnit = distanceUnit
        // A Siri request can arrive while the app is still launching. SwiftUI's scene phase can
        // read active before UIKit does, so also retry at the moment UIKit reports active.
        activeObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main
        ) { [weak self] _ in self?.runPendingRequest() }
        session.delegate = self
        session.delegateQueue = .main
        do {
            try FileManager.default.createDirectory(at: roomDirectory, withIntermediateDirectories: true)
            rooms = try FileManager.default.contentsOfDirectory(at: roomDirectory, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension == "json" }
                .map { try JSONDecoder().decode(SavedRoom.self, from: Data(contentsOf: $0)) }
                .sorted { $0.name < $1.name }
        } catch { memoryStatus = "Could not load saved rooms: \(error.localizedDescription)" }
        let lastMap = UserDefaults.standard.string(forKey: "lastEnvironmentMap")
        if let lastMap, rooms.contains(where: { $0.id == lastMap }) { selectedRoomID = lastMap }
        else if rooms.count == 1 { selectedRoomID = rooms[0].id }
        prepareBackend()
    }

    private func prepareBackend() {
        busy = true
        message = "Loading on-device models…"
        worker.async { [weak self] in
            guard let self else { return }
            var detail: String
            var ready = false
            var classes: [String] = []
            do {
                guard let resources = Bundle.main.resourceURL else {
                    throw NSError(domain: "Models", code: 1, userInfo: [NSLocalizedDescriptionKey: "Bundled models are missing."])
                }
                func verify(_ filename: String, manifest: String, artifact: Bool) throws -> (String, [String: Any]) {
                    let data = try Data(contentsOf: resources.appendingPathComponent(manifest))
                    guard let metadata = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                          let expected = artifact ? (metadata["artifacts"] as? [String: String])?[filename] : metadata["sha256"] as? String else {
                        throw NSError(domain: "Models", code: 2, userInfo: [NSLocalizedDescriptionKey: "Model manifest is invalid."])
                    }
                    let model = try Data(contentsOf: resources.appendingPathComponent(filename), options: .mappedIfSafe)
                    let hash = SHA256.hash(data: model).map { String(format: "%02x", $0) }.joined()
                    guard hash == expected else {
                        throw NSError(domain: "Models", code: 3, userInfo: [NSLocalizedDescriptionKey: "Bundled model failed integrity verification."])
                    }
                    return (hash, metadata)
                }
                let (_, detectorManifest) = try verify("yoloe-26n-seg.onnx", manifest: "yoloe-26n-seg.manifest.json", artifact: true)
                let (encoderHash, _) = try verify("personal_encoder.onnx", manifest: "personal_encoder.manifest.json", artifact: false)
                let directory = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
                let result = self.backend.configure(withResources: resources.path,
                    database: directory.appendingPathComponent("personal_items.db").path,
                    encoderIdentity: "mobileclip2-s0/dfndr2b/" + encoderHash)
                detail = result.message
                classes = self.backend.supportedClasses()
                ready = result.status != "unavailable" && classes == detectorManifest["classes"] as? [String]
                if !ready && result.status != "unavailable" { detail = "Detector labels do not match the bundled manifest." }
            } catch { detail = "On-device setup failed: \(error.localizedDescription)" }
            DispatchQueue.main.async {
                self.busy = false
                self.backendReady = ready
                self.supportedClasses = classes
                self.message = detail
                // A remembered target from another model version may no longer exist.
                if !classes.isEmpty && !classes.contains(self.target) { self.target = classes[0] }
                if ready {
                    self.refreshSavedState()
                    // Teach Siri the object names, then run any request that launched the app.
                    BlindNavigatorShortcuts.updateAppShortcutParameters()
                    self.runPendingRequest()
                    // Device check from Xcode or devicectl, like --self-test: start describing without a tap.
                    if ProcessInfo.processInfo.arguments.contains("--start-describing") { self.requestDescribe() }
                }
                if ready && ProcessInfo.processInfo.arguments.contains("--self-test") { self.testSamplePhoto() }
            }
        }
    }

    private func point(_ frame: ARFrame) -> MapPoint {
        let p = frame.camera.transform.columns.3
        return MapPoint(x: Double(p.x), y: Double(p.y), z: Double(p.z))
    }
    private var worldURL: URL { roomDirectory.appendingPathComponent(sessionID + ".worldnav") }
    private func persistWorld() {
        do {
            try JSONEncoder().encode(world).write(to: worldURL, options: .atomic)
            lastWorldWrite = Date()
        } catch { routeStatus = "Could not save spatial memory: \(error.localizedDescription)" }
    }
    private func updateGeometry(_ frame: ARFrame) {
        guard Date().timeIntervalSince(lastGeometryUpdate) > 1 else { return }
        lastGeometryUpdate = Date()
        for anchor in frame.anchors {
            guard let plane = anchor as? ARPlaneAnchor, plane.alignment == .vertical else { continue }
            let geometry = plane.geometry
            guard geometry.boundaryVertices.count >= 3 else { continue }
            var vertices: [MapPoint] = []
            for i in 0..<geometry.boundaryVertices.count {
                let v = geometry.boundaryVertices[i]
                let p = plane.transform * SIMD4<Float>(v.x, v.y, v.z, 1)
                vertices.append(MapPoint(x: Double(p.x), y: Double(p.y), z: Double(p.z)))
            }
            guard let low = vertices.map(\.y).min(), let high = vertices.map(\.y).max(), high - low > 1.2 else { continue }
            // Extreme projections along the plane's horizontal tangent, in linear time.
            let normal = plane.transform.columns.1
            let tangentX = -Double(normal.z), tangentZ = Double(normal.x)
            func projection(_ p: MapPoint) -> Double { p.x * tangentX + p.z * tangentZ }
            guard let a = vertices.min(by: { projection($0) < projection($1) }),
                  let b = vertices.max(by: { projection($0) < projection($1) }) else { continue }
            world.updateWall(MappedWall(id: plane.identifier.uuidString, a: a,
                b: b, seen: Date().timeIntervalSince1970))
        }
        routeStatus = "\(world.walls.count) mapped vertical surfaces · \(world.doors.filter { $0.stable }.count) stable door waypoints. Direct guidance unless a mapped surface blocks the target."
        if Date().timeIntervalSince(lastWorldWrite) > 10 { persistWorld() }
    }
    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        // Reset/removal callbacks during restoration must not erase the saved map's doors.
        guard running, !demoMode, motionWasNormal, let frame = session.currentFrame,
              case .normal = frame.camera.trackingState else { return }
        let ids = Set(anchors.map { $0.identifier.uuidString })
        world.walls.removeAll { ids.contains($0.id) }
        world.doors.removeAll { ids.contains($0.wallID) }
    }
    private var targetIdentity: String {
        let personal = personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        return personal.isEmpty ? "category:" + canonicalCategory(target) : "personal:" + personal
    }
    var targetMapToRestore: SavedRoom? {
        guard isPersonalSearch else { return nil }
        guard world.predicted(item: targetIdentity) == nil,
              !savedLocations.contains(where: { $0.identity == targetIdentity && $0.room == sessionID }) else { return nil }
        return savedLocations.filter { $0.identity == targetIdentity }.compactMap { location in
            rooms.first { $0.id == location.room }
        }.first
    }
    func restoreTargetMap() {
        guard let map = targetMapToRestore, !savingRoom, !clearingCache else { return }
        stop()
        selectedRoomID = map.id
        start()
    }
    /// Guidance for the screen, and the short form that is spoken.
    struct Guidance {
        let display: String
        let spoken: String
    }
    private func routeGuidance(_ frame: ARFrame, nativeTarget: [NSNumber]) -> Guidance {
        routeWaypoint = nil
        routeArrived = false
        guard isPersonalSearch else {
            let text = genericRoomGuidance(frame)
            return Guidance(display: text, spoken: text)
        }
        let personal = personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        let identity = personal.isEmpty ? "category:" + canonicalCategory(target) : "personal:" + personal
        let aligned = nativeTarget.count == 3 ? MapPoint(x: nativeTarget[0].doubleValue,
            y: nativeTarget[1].doubleValue, z: nativeTarget[2].doubleValue) : nil
        let fallback = aligned ?? savedLocations.first { $0.identity == identity && $0.room == sessionID }?.point
        let here = point(frame)
        var destination: MapPoint?
        var decision = WorldGuidance.blocked
        var alternative = false
        // A known blocked spot with no usable doorway is skipped, not a request to map walls.
        for _ in 0..<(world.observations.count + 2) {
            let choice = nearbySearch.next(item: identity, from: here, observations: world.observations,
                fallback: fallback, range: .infinity, now: ProcessInfo.processInfo.systemUptime)
            switch choice {
            case .noMemory:
                return Guidance(display: freshAfterRecovery
                                    ? "Searching with the camera. Saved locations are kept but not aligned yet."
                                    : "Searching with the camera. No remembered location here yet.",
                                spoken: "Searching.")
            case .notNearby:
                return Guidance(display: "No remembered location is usable on this level. Still searching with the camera.",
                                spoken: "Not remembered nearby. Still searching.")
            case .exhausted:
                return Guidance(display: "Remembered places have been tried or are blocked. Still searching with the camera.",
                                spoken: "Checked nearby places. Still searching.")
            case .area(let target, let next):
                destination = target
                alternative = next
                decision = worldNavigator.next(from: here, target: target, memory: world)
            }
            if case .blocked = decision { nearbySearch.skipCurrent(); worldNavigator.reset(); continue }
            break
        }
        guard let destination else { return Guidance(display: "Searching with the camera.", spoken: "Searching.") }
        let next = alternative ? "Next place. " : ""
        func bearing(to point: MapPoint) -> String {
            let delta = SIMD3<Float>(Float(point.x - here.x), 0, Float(point.z - here.z))
            let camera = frame.camera.transform
            let right = simd_dot(delta, SIMD3(camera.columns.1.x, camera.columns.1.y, camera.columns.1.z))
            let forward = -simd_dot(delta, SIMD3(camera.columns.2.x, camera.columns.2.y, camera.columns.2.z))
            return forward < 0 ? "behind you" : abs(right) < 0.3 * max(forward, 0.1) ? "ahead" : right < 0 ? "to your left" : "to your right"
        }
        func meters(_ value: Double) -> String { String(format: "%.1f", value) }
        switch decision {
        case .blocked:
            return Guidance(display: "No reachable remembered place nearby. Still searching with the camera.",
                            spoken: "No reachable place nearby. Still searching.")
        case .nearby:
            routeArrived = true
            return Guidance(display: next + "You are near where it was last seen. Scan slowly; the next likely place is tried if it is not found.",
                            spoken: next + "Last location. Look around.")
        case .direct(let target):
            routeWaypoint = target
            let distance = here.distance(target)
            return Guidance(display: next + "Last seen \(bearing(to: target)), about \(meters(distance)) meters. It may have moved.",
                            spoken: next + "Last seen \(bearing(to: target)), \(Phrase.distance(distance)).")
        case .doorway(let door, let crossing):
            routeWaypoint = door
            let distance = here.distance(door)
            let straightLine = "Last seen \(bearing(to: destination)), \(meters(here.distance(destination))) meters in a straight line. "
            if crossing {
                return Guidance(display: next + straightLine + "Go through the doorway \(bearing(to: door)), about \(meters(distance)) meters, if the opening is clear.",
                                spoken: next + "Doorway \(bearing(to: door)), \(Phrase.distance(distance)). Check it is clear.")
            }
            return Guidance(display: next + straightLine + "A wall is in the way. Doorway \(bearing(to: door)), about \(meters(distance)) meters. Check that the door is open.",
                            spoken: next + "Doorway \(bearing(to: door)), \(Phrase.distance(distance)).")
        }
    }
    private func genericRoomGuidance(_ frame: ARFrame) -> String {
        let pose = frame.camera.transform
        let here = point(frame)
        let decision = roomSearch.next(item: canonicalCategory(target), from: here,
            forwardX: -Double(pose.columns.2.x), forwardZ: -Double(pose.columns.2.z),
            memory: world, now: ProcessInfo.processInfo.systemUptime)
        func direction(_ goal: MapPoint) -> String {
            let dx = goal.x - here.x, dz = goal.z - here.z
            let right = dx * Double(pose.columns.1.x) + dz * Double(pose.columns.1.z)
            let forward = -(dx * Double(pose.columns.2.x) + dz * Double(pose.columns.2.z))
            let bearing = forward < 0 ? "behind you" : abs(right) < 0.3 * max(forward, 0.1) ? "ahead" : right < 0 ? "to your left" : "to your right"
            return "\(bearing), about \(String(format: "%.1f", here.distance(goal))) meters"
        }
        switch decision {
        case .scan(let sectors, let seconds):
            roomSearchStatus = "\(sectors)/8 viewing directions checked · \(Int(seconds)) seconds looking around."
            return "Look around slowly. Stay where you are."
        case .findDoor:
            roomSearchStatus = "Camera sweep completed. Looking for a usable exit."
            return "Not found. Look for a doorway."
        case .doorway(let goal, let crossing):
            routeWaypoint = goal
            roomSearchStatus = "Camera sweep completed; trying an exit."
            return crossing ? "Doorway \(direction(goal)). Check it is clear." : "Doorway \(direction(goal)). Check it is open."
        case .enteredRoom:
            roomSearchStatus = "Entered another area; room coverage reset."
            return "New area. Look around slowly."
        }
    }
    func restartRoomSearch() {
        targetLock.reset()
        lockedNavigator.reset()
        roomSearch.reset()
        roomSearchStatus = "Restarting coverage of the current room."
    }

    func tryNextArea() {
        targetLock.reset()
        lockedNavigator.reset()
        nearbySearch.skipCurrent()
        worldNavigator.reset()
        message = "Trying the next likely place."
        feedback.say("Trying the next place.")
    }
    func retryNearbyAreas() {
        nearbySearch.reset()
        targetLock.reset()
        lockedNavigator.reset()
        roomSearch.reset()
        worldNavigator.reset()
        message = "Checking remembered nearby places again."
        feedback.say("Checking nearby places again.")
    }
    func recoverLiveFinding() {
        guard running, !demoMode else { return }
        // Preserve the last aligned memory before giving the camera a fresh origin.
        persistWorld()
        // A fresh AR origin cannot reuse the saved world's positions or obstacle geometry.
        generation = UUID()
        recovery.didRecover()
        waitingForRelocalization = false
        freshAfterRecovery = true
        session.pause()
        sessionID = UUID().uuidString
        selectedRoomID = ""
        activeRoomName = "" // Do not automatically replace the last good saved environment.
        roomName = "Current surroundings"
        world = WorldMemory()
        nearbySearch.reset()
        targetLock.reset()
        lockedNavigator.reset()
        roomSearch.reset()
        worldNavigator.reset()
        motionWasNormal = false
        wallProximity.reset()
        wallWarning = nil
        if enrollNextFrame != 0 { enrollmentMessage = "Capture interrupted by tracking restart. Tap Save enrollment view again." }
        abnormalSince = nil
        trackingTrouble = false
        enrollNextFrame = 0
        worker.async { self.backend.resetMotion() }
        lastSubmitted = 0
        frameID = 0
        lastFrameAt = Date()
        lastResultAt = Date()
        lastGeometryUpdate = .distantPast
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.vertical]
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) { config.frameSemantics.insert(.sceneDepth) }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        tracking = "Restarting live tracking"
        memoryStatus = "Restarting live tracking. Saved locations are kept."
        message = memoryStatus
        spokenGuidance = "Restarting tracking."
        scene = []
        feedback.stop()
        feedback.say(spokenGuidance)
    }

    func clearMemory(personal: Bool) {
        guard !running, !starting, !savingRoom, !clearingCache, backendReady else { return }
        clearingCache = true
        let directory = roomDirectory
        worker.async {
            do {
                try self.backend.clearMemory(personal)
                for url in try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
                    if personal && url.pathExtension == "worldnav" {
                        var memory = try JSONDecoder().decode(WorldMemory.self, from: Data(contentsOf: url))
                        memory.clearPersonal()
                        try JSONEncoder().encode(memory).write(to: url, options: .atomic)
                    } else if !personal && ["json", "worldnav", "routes"].contains(url.pathExtension) {
                        try FileManager.default.removeItem(at: url)
                    } else if personal && url.pathExtension == "routes" {
                        // Retired room-route files can also contain personal observation names.
                        try FileManager.default.removeItem(at: url)
                    }
                }
                DispatchQueue.main.async {
                    if personal {
                        self.savedItems = []
                        self.personalName = ""
                        self.world.clearPersonal()
                    } else {
                        self.rooms = []
                        self.selectedRoomID = ""
                        self.roomName = ""
                        self.creatingNewEnvironment = false
                        UserDefaults.standard.removeObject(forKey: "lastEnvironmentMap")
                        self.world = WorldMemory()
                        self.routeStatus = "Spatial memory is empty. Scan to learn walls and doors."
                        self.doorStatus = "No saved door waypoints."
                    }
                    self.worldNavigator.reset()
                    self.clearingCache = false
                    self.memoryStatus = personal ? "Personal items and their location history cleared." : "Spatial maps, doors, walls and location history cleared."
                    self.refreshSavedState()
                }
            } catch {
                DispatchQueue.main.async {
                    self.clearingCache = false
                    self.memoryStatus = "Clearing stopped with an error; some data may already be removed: \(error.localizedDescription)"
                    self.refreshSavedState()
                }
            }
        }
    }

    func roomLabel(_ id: String) -> String {
        rooms.first(where: { $0.id == id })?.name ?? (id == sessionID && running ? "Current unsaved environment" : "Environment map unavailable")
    }

    func selectItem(_ item: SavedPersonalItem) {
        guard !running, !starting else { return }
        personalName = item.name
        if let category = supportedClasses.first(where: { canonicalCategory($0) == canonicalCategory(item.category) }) {
            target = category
        }
        confirmSelection()
    }
    func canFind(_ item: SavedPersonalItem) -> Bool {
        supportedClasses.contains { canonicalCategory($0) == canonicalCategory(item.category) }
    }
    func usePersonalEntry() {
        guard !running, !starting, !personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              supportedClasses.contains(target) else { return }
        confirmSelection()
    }
    func chooseCategory(_ category: String) {
        guard !running, !starting else { return }
        personalName = ""
        target = category
        confirmSelection()
    }
    /// Choosing an object switches to Find mode and shows the choice in the guidance card.
    /// VoiceOver already reads the focused control, so the app speaks only without VoiceOver.
    private func confirmSelection() {
        mode = .find
        message = "Ready to find \(targetTitle). Press Start."
        if !UIAccessibility.isVoiceOverRunning { feedback.say("\(spokenTarget) selected.") }
    }

    /// The object being looked for, as people read it.
    var targetTitle: String {
        let personal = personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        return personal.isEmpty ? ObjectNames.displayName(target) : "\(personal) (your \(target))"
    }
    /// The object being looked for, as people hear it: just the name.
    private var spokenTarget: String {
        let personal = personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        return personal.isEmpty ? ObjectNames.displayName(target) : personal
    }
    /// The latest guidance in the chosen distance units.
    var displayMessage: String {
        if message.hasPrefix("Caution:") { return distanceUnit.apply(to: Phrase.hazard(native: message)) }
        let text = running && mode == .find && !spokenGuidance.isEmpty && enrollNextFrame == 0 ? spokenGuidance : message
        return distanceUnit.apply(to: text)
    }
    var statusLine: String {
        if running {
            let place = activeRoomName.isEmpty ? "" : " · " + activeRoomName
            let activity = mode == .describe ? "Describing" : "Finding \(targetTitle)"
            return (demoMode ? "Demo · " : "") + activity + " · " + tracking + place
        }
        if starting { return "Starting the camera" }
        return backendReady ? "Stopped · \(supportedClasses.count) object types available" : "Loading on-device models"
    }
    /// What Siri reads back for "What does Blind Navigator see?".
    var spokenStatus: String {
        guard running || starting else { return "Blind Navigator is stopped." }
        let prefix = demoMode ? "Demo mode. " : ""
        if message.hasPrefix("Caution:") { return Phrase.hazard(native: message) }
        if mode == .describe && !demoMode { return prefix + Phrase.summary(scene) }
        return prefix + (spokenGuidance.isEmpty ? displayMessage : spokenGuidance)
    }

    func toggleFinding() {
        if running || starting {
            stop()
            feedback.say("Stopped.")
        } else {
            start()
        }
    }

    /// Siri, Shortcuts and the Action button ask here. `nil` starts the mode and object used
    /// most recently. The camera starts once the models are ready and the app is visible.
    func requestFind(id: String?) {
        pendingRequest = id.map { .find($0) } ?? .startLast
        runPendingRequest()
    }
    func requestDescribe() {
        pendingRequest = .describe
        runPendingRequest()
    }
    func sceneBecameActive() { runPendingRequest() }
    private func runPendingRequest() {
        guard let request = pendingRequest, backendReady,
              UIApplication.shared.applicationState == .active else { return }
        pendingRequest = nil
        if running || starting { stop(reason: "Switching.") }
        switch request {
        case .describe:
            mode = .describe
        case .startLast:
            break
        case .find(let id):
            guard select(findableID: id) else {
                message = "That object is not available with the loaded model. Choose another object."
                feedback.say("That object isn't available.")
                return
            }
            mode = .find
        }
        start()
    }
    private func select(findableID id: String) -> Bool {
        let personalPrefix = "personal:", categoryPrefix = "category:"
        if id.hasPrefix(personalPrefix) {
            let name = String(id.dropFirst(personalPrefix.count))
            guard let category = savedItems.first(where: { $0.name == name })?.category
                    ?? FindableCatalog.personal().first(where: { $0.name == name })?.category,
                  let match = supportedClasses.first(where: { canonicalCategory($0) == canonicalCategory(category) })
            else { return false }
            personalName = name
            target = match
            return true
        }
        guard id.hasPrefix(categoryPrefix) else { return false }
        let name = String(id.dropFirst(categoryPrefix.count))
        guard let match = supportedClasses.first(where: { canonicalCategory($0) == canonicalCategory(name) }) else { return false }
        personalName = ""
        target = match
        return true
    }
    private func canonicalCategory(_ value: String) -> String {
        switch value { case "water bottle": return "bottle"; case "dining table": return "table"; case "sofa": return "couch"; default: return value }
    }
    func findRemembered(_ location: RememberedLocation) {
        guard !running, !starting else { return }
        personalName = location.personal
        if let category = supportedClasses.first(where: { canonicalCategory($0) == canonicalCategory(location.category) }) { target = category }
        if rooms.contains(where: { $0.id == location.room }) { selectedRoomID = location.room }
        confirmSelection()
    }
    func newRoom() {
        stop()
        selectedRoomID = ""
        creatingNewEnvironment = true
        roomName = ""
        memoryStatus = "Enter an environment name, then start. Existing maps remain saved."
    }
    func refreshSavedState() {
        guard backendReady, !refreshingSavedState else { return }
        refreshingSavedState = true
        lastListRefresh = Date()
        worker.async {
            do {
                let state = try self.backend.savedState()
                let items = (state["items"] as? [[String: Any]] ?? []).compactMap { row -> SavedPersonalItem? in
                    guard let name = row["name"] as? String, let category = row["category"] as? String,
                          let views = row["views"] as? Int, let negatives = row["negatives"] as? Int else { return nil }
                    return SavedPersonalItem(name: name, category: category, views: views, negatives: negatives)
                }
                let locations = (state["locations"] as? [[String: Any]] ?? []).compactMap { row -> RememberedLocation? in
                    guard let room = row["room"] as? String, let identity = row["identity"] as? String,
                          let category = row["category"] as? String, let personal = row["personal"] as? String,
                          let seen = row["seen"] as? Double, let x = row["x"] as? Double,
                          let y = row["y"] as? Double, let z = row["z"] as? Double else { return nil }
                    return RememberedLocation(room: room, identity: identity, category: category, personal: personal, seen: Date(timeIntervalSince1970: seen), point: MapPoint(x: x, y: y, z: z))
                }
                DispatchQueue.main.async {
                    self.savedItems = items
                    self.savedLocations = locations.filter { !$0.personal.isEmpty }
                    self.refreshingSavedState = false
                    // Drop a remembered personal name that was typed but never enrolled.
                    if let restored = self.restoredPersonalName {
                        self.restoredPersonalName = nil
                        if self.personalName == restored && !items.contains(where: { $0.name == restored }) {
                            self.personalName = ""
                        }
                    }
                    if FindableCatalog.storePersonal(items.map { ($0.name, $0.category) }) {
                        BlindNavigatorShortcuts.updateAppShortcutParameters()
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.memoryStatus = "Cannot read saved items: \(error.localizedDescription)"
                    self.refreshingSavedState = false
                }
            }
        }
    }
    func saveRoom() {
        guard running, !demoMode, !savingRoom, let frame = session.currentFrame,
              case .normal = frame.camera.trackingState else { return }
        guard frame.worldMappingStatus == .mapped else {
            memoryStatus = "Scan more of the room slowly before saving its map."
            return
        }
        let name = activeRoomName.isEmpty ? roomName.trimmingCharacters(in: .whitespacesAndNewlines) : activeRoomName
        guard !name.isEmpty else { memoryStatus = "Enter an environment name before saving."; return }
        let token = generation, id = sessionID
        savingRoom = true
        lastMapSave = Date()
        session.getCurrentWorldMap { map, error in
            DispatchQueue.main.async {
                guard self.generation == token else { self.savingRoom = false; return }
                guard let map else {
                    self.savingRoom = false
                    self.memoryStatus = "Could not save room: \(error?.localizedDescription ?? "Map unavailable")"
                    return
                }
                let destination = self.roomDirectory.appendingPathComponent(id + ".json")
                self.worker.async {
                    do {
                        let data = try NSKeyedArchiver.archivedData(withRootObject: map, requiringSecureCoding: true)
                        let room = SavedRoom(id: id, name: name, map: data)
                        try JSONEncoder().encode(room).write(to: destination, options: .atomic)
                        DispatchQueue.main.async {
                            self.rooms.removeAll { $0.id == id }
                            self.rooms.append(room)
                            UserDefaults.standard.set(id, forKey: "lastEnvironmentMap")
                            self.rooms.sort { $0.name < $1.name }
                            self.savingRoom = false
                            if self.generation == token {
                                self.selectedRoomID = id
                                self.activeRoomName = name
                                self.memoryStatus = "Environment saved: \(name). Locations can be restored on your next visit."
                            }
                        }
                    } catch {
                        DispatchQueue.main.async {
                            self.savingRoom = false
                            self.memoryStatus = "Could not save room: \(error.localizedDescription)"
                        }
                    }
                }
            }
        }
    }

    func start() {
        guard !running, !starting, !clearingCache else { return }
        if mode == .find {
            let selected = target.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !selected.isEmpty else { message = "Choose an object to find."; feedback.say(message); return }
            target = selected
        }
        needsSettings = false
        generation = UUID()
        narrator.reset()
        targetLock.reset()
        lockedNavigator.reset()
        statusAnnouncer.reset()
        trackingStatusActive = false
        scene = []
        spokenGuidance = ""
        if demoMode {
            running = true
            demoStep = 0
            tracking = "Demo · simulated data"
            diagnostics = "Camera off · no real detections"
            showDemoStep()
            return
        }
        guard backendReady else { message = "On-device models are not ready. " + message; return }
        guard ARWorldTrackingConfiguration.isSupported else {
            message = "ARKit is unavailable here. Use Demo mode or a supported iPad or iPhone."
            feedback.say("Camera tracking is not available on this device.")
            return
        }
        if selectedRoomID.isEmpty && !creatingNewEnvironment {
            if mode == .find, let map = targetMapToRestore { selectedRoomID = map.id }
            else if rooms.count == 1 { selectedRoomID = rooms[0].id }
        }
        starting = true
        let token = generation
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: startCamera(token: token)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] allowed in
                DispatchQueue.main.async {
                    guard let self, self.generation == token else { return }
                    if allowed { self.startCamera(token: token) } else { self.permissionDenied() }
                }
            }
        default: permissionDenied()
        }
    }

    private func permissionDenied() {
        starting = false
        needsSettings = true
        message = "Camera access is off. Enable Camera in Settings or use Demo mode."
        feedback.say("Camera access is off. Turn it on in Settings.")
    }

    private func startCamera(token: UUID) {
        guard generation == token else { return }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.vertical]
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        }
        if let room = rooms.first(where: { $0.id == selectedRoomID }) {
            do {
                guard let map = try NSKeyedUnarchiver.unarchivedObject(ofClass: ARWorldMap.self, from: room.map) else {
                    throw NSError(domain: "Room", code: 1, userInfo: [NSLocalizedDescriptionKey: "Saved map is unreadable."])
                }
                config.initialWorldMap = map
                sessionID = room.id
                UserDefaults.standard.set(room.id, forKey: "lastEnvironmentMap")
                activeRoomName = room.name
                memoryStatus = "Restoring \(room.name). Live tracking resumes if alignment stalls."
            } catch {
                starting = false
                message = "Cannot restore room: \(error.localizedDescription). Choose New room to create a separate map."
                return
            }
        } else {
            sessionID = UUID().uuidString
            activeRoomName = roomName.trimmingCharacters(in: .whitespacesAndNewlines)
            if activeRoomName.isEmpty { activeRoomName = "My environment"; roomName = activeRoomName }
            memoryStatus = activeRoomName.isEmpty ? "Locations are being recorded, but name and save a room to restore them later." : "Learning \(activeRoomName) in the background while finding objects."
        }
        lastMapSave = Date.distantPast
        motionWasNormal = false
        wallProximity.reset()
        wallWarning = nil
        worker.async { self.backend.resetMotion() }
        do {
            world = FileManager.default.fileExists(atPath: worldURL.path)
                ? try JSONDecoder().decode(WorldMemory.self, from: Data(contentsOf: worldURL)) : WorldMemory()
            world.observations.removeAll { !$0.item.hasPrefix("personal:") }
        } catch {
            world = WorldMemory()
            routeStatus = "Spatial memory could not be read: \(error.localizedDescription)"
        }
        worldNavigator.reset()
        nearbySearch.reset()
        targetLock.reset()
        lockedNavigator.reset()
        roomSearch.reset()
        freshAfterRecovery = false
        waitingForRelocalization = config.initialWorldMap != nil
        recovery.begin(restoring: waitingForRelocalization, now: ProcessInfo.processInfo.systemUptime)
        lastGeometryUpdate = .distantPast
        frameID = 0
        lastSubmitted = 0
        lastFrameAt = Date()
        lastResultAt = Date()
        running = true
        starting = false
        tracking = "Initializing"
        message = "Move the \(deviceWord) slowly to start tracking."
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        watchdog?.invalidate()
        watchdog = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            guard let self, self.running, !self.demoMode else { return }
            if self.enrollNextFrame != 0 && !self.busy && ProcessInfo.processInfo.systemUptime >= self.enrollmentDeadline {
                self.enrollNextFrame = 0
                self.enrollmentMessage = "No view was saved within 20 seconds. Check the category and lighting, then tap Save enrollment view again."
            }
            if self.recovery.takeTimeout(now: ProcessInfo.processInfo.systemUptime) {
                self.recoverLiveFinding()
                return
            }
            if Date().timeIntervalSince(self.lastFrameAt) > 2 {
                self.stop(reason: "Camera frames stopped. Start a new session.")
                self.feedback.say("Camera stopped.")
            } else if Date().timeIntervalSince(self.lastResultAt) > 2,
                      self.tracking == "Tracking normal" {
                // Stale guidance must not continue; say "Paused" only if it lasts.
                self.message = "Guidance paused. Waiting for a fresh result."
                self.spokenGuidance = "Paused. Waiting for camera."
                self.feedback.stopCues()
                self.statusAnnouncer.update("Paused.", now: ProcessInfo.processInfo.systemUptime)
                self.speakDueStatus()
            }
        }
        feedback.say(mode == .describe ? "Describing surroundings." : "Finding \(spokenTarget).")
    }

    private var deviceWord: String { UIDevice.current.userInterfaceIdiom == .pad ? "iPad" : "phone" }

    /// Speaks a lasting status (tracking trouble, pauses) when the app is quiet.
    private func speakDueStatus() {
        let now = ProcessInfo.processInfo.systemUptime
        guard let status = statusAnnouncer.due(now: now), feedback.say(status, priority: .routine) else { return }
        statusAnnouncer.markSpoken(status, now: now)
    }

    private func trackingPhrase(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal: return ""
        case .notAvailable: return "Tracking unavailable."
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: return "Move slower."
            case .insufficientFeatures: return "Point at a brighter area."
            case .relocalizing: return "Restoring map."
            default: return "Move the \(deviceWord) slowly."
            }
        }
    }

    func stop(reason: String = "Stopped. Start when you are ready.") {
        if running && !demoMode { persistWorld() }
        generation = UUID() // Invalidate permission callbacks and in-flight results.
        session.pause()
        watchdog?.invalidate()
        watchdog = nil
        running = false
        starting = false
        tracking = "Stopped"
        waitingForRelocalization = false
        diagnostics = "No active capture"
        message = reason
        if enrollNextFrame != 0 { enrollmentMessage = "Capture stopped. Any save already in progress will finish and update this status." }
        enrollNextFrame = 0
        narrator.reset()
        targetLock.reset()
        lockedNavigator.reset()
        statusAnnouncer.reset()
        trackingStatusActive = false
        abnormalSince = nil
        trackingTrouble = false
        scene = []
        spokenGuidance = ""
        feedback.stop()
    }

    /// Says the current guidance again now. In Describe mode: everything in view.
    func repeatGuidance() {
        if running && message.hasPrefix("Caution:") {
            feedback.say(Phrase.hazard(native: message))
            return
        }
        if running && mode == .describe && !demoMode {
            feedback.say(Phrase.summary(scene))
            narrator.markSpoken(Phrase.groups(scene).map(\.category), now: ProcessInfo.processInfo.systemUptime)
        } else if running && !spokenGuidance.isEmpty {
            feedback.say(spokenGuidance)
        } else {
            feedback.say(Phrase.spoken(native: message))
        }
    }

    func testSamplePhoto() {
        guard !running, !starting, !busy else { return }
        busy = true
        generation = UUID()
        let token = generation
        guard backendReady, let path = Bundle.main.path(forResource: "original", ofType: "png") else { busy = false; return }
        message = "Running the real detector on the sample photo…"
        worker.async { [weak self] in
            guard let self else { return }
            let result = self.backend.testSample(path)
            DispatchQueue.main.async {
                self.busy = false
                guard self.generation == token else { return }
                self.message = result.message
                if ProcessInfo.processInfo.arguments.contains("--self-test"),
                   let directory = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                    try? result.message.write(to: directory.appendingPathComponent("self-test.txt"), atomically: true, encoding: .utf8)
                }
                self.tracking = "Sample photo · camera off"
                self.diagnostics = "Real model inference on the repository sample · no live camera or depth"
                self.feedback.say(result.message)
            }
        }
    }

    func enrollView(negative: Bool = false) {
        guard running, !demoMode, enrollNextFrame == 0 else { return }
        guard !personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            enrollmentMessage = "Enter a personal item name before saving."; return
        }
        guard !negative || personalViewCount > 0 else {
            enrollmentMessage = "Save a view of your item before saving lookalikes."; return
        }
        enrollmentRequest = UUID()
        enrollmentDeadline = ProcessInfo.processInfo.systemUptime + 20
        enrollNextFrame = negative ? 2 : 1
        enrollmentMessage = "Waiting for one \(target). Keep your item clearly in view."
        message = enrollmentMessage
    }

    func nextDemoStep() {
        guard demoMode, running else { return }
        demoStep = (demoStep + 1) % 5
        showDemoStep()
    }

    private func showDemoStep() {
        let examples = mode == .describe ? [
            "Demo: chair ahead, 2 meters. Door left.",
            "Demo: person right, 3 meters.",
            "Demo: table ahead, 1.2 meters.",
            "Demo hazard: chair ahead. Pause and check your surroundings.",
            "Demo: nothing recognized in view."
        ] : [
            "Demo: searching for your \(target).",
            "Demo: \(target) left, 3 meters.",
            "Demo: \(target) ahead, 1 meter.",
            "Demo hazard: chair ahead. Pause and check your surroundings.",
            "Demo: you reached the target area."
        ]
        message = examples[demoStep]
        spokenGuidance = demoStep == 3 ? "Demo. Caution, chair ahead." : message
        if demoStep == 3 { feedback.hazard(spokenGuidance) } else { feedback.say(message) }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard running, !demoMode else { return }
        lastFrameAt = Date()
        let now = ProcessInfo.processInfo.systemUptime
        // Frames arrive about 60 times a second: publish only changes, or the whole screen
        // redraws constantly under VoiceOver.
        var state = tracking
        switch frame.camera.trackingState {
        case .normal:
            state = "Tracking normal"
            recovery.update(normal: true, relocalizing: false, now: now)
            if waitingForRelocalization { memoryStatus = "Saved surroundings aligned. Remembered locations are available." }
            waitingForRelocalization = false
        case .notAvailable: state = "Tracking unavailable"
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: state = "Move the device more slowly"
            case .insufficientFeatures: state = "Point toward a well-lit, textured area"
            case .relocalizing:
                state = "Restoring saved coordinates"
                recovery.update(normal: false, relocalizing: true, now: now)
                waitingForRelocalization = true
            default: state = "Initializing tracking"
            }
        }
        if tracking != state { tracking = state }
        if case .normal = frame.camera.trackingState {
            abnormalSince = nil
            if trackingTrouble { trackingTrouble = false }
            statusAnnouncer.update(nil, now: now)
        } else {
            if abnormalSince == nil { abnormalSince = now }
            if let since = abnormalSince, now - since > 4, !trackingTrouble { trackingTrouble = true }
        }
        let spatialReady: Bool
        if case .normal = frame.camera.trackingState { spatialReady = true } else { spatialReady = false }
        guard spatialReady else {
            if motionWasNormal {
                worker.async { self.backend.resetMotion() }
                feedback.stop()
            }
            motionWasNormal = false
            if mode == .describe { feedback.stopCues() }
            scene = []
            spokenGuidance = ""
            worldNavigator.reset()
            roomSearch.pause()
            wallProximity.reset()
            wallWarning = nil
            message = waitingForRelocalization ? "Aligning map. Collision warnings paused." : "Tracking paused. Hold steady."
            statusAnnouncer.update(message, now: now)
            if mode == .find {
                feedback.updateProximity(ProximityCue(direction: .ahead, distance: nil, pattern: .trackingLost))
            } else { speakDueStatus() }
            return
        }
        motionWasNormal = true
        updateGeometry(frame)
        wallWarning = wallProximity.warning(from: point(frame), memory: world, now: frame.timestamp)
        if spatialReady && frame.worldMappingStatus == .mapped && Date().timeIntervalSince(lastMapSave) >= 20 && !activeRoomName.isEmpty {
            saveRoom()
        }
        guard !busy, frame.timestamp - lastSubmitted >= 0.2 else { return }
        busy = true
        lastSubmitted = frame.timestamp
        frameID += 1
        let token = generation
        let currentSession = sessionID
        let currentFrame = frameID
        // Describe mode sends no target: the pipeline reports everything it recognizes.
        let describing = mode == .describe
        let selectedTarget = describing ? "" : target
        let submittedAt = Date()
        let personal = describing ? "" : personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        let enrollment = describing ? 0 : enrollNextFrame
        let captureRequest = enrollmentRequest
        let resolution = frame.camera.imageResolution
        let aspect = resolution.height / resolution.width
        if abs(cameraAspectRatio - aspect) > 0.001 { cameraAspectRatio = aspect }
        let position = frame.camera.transform.columns.3
        let details = "Frame \(currentFrame) · \(Int(resolution.width))×\(Int(resolution.height))\nDepth: \(frame.sceneDepth == nil ? "unavailable" : "available")\nPosition (m): \(String(format: "%.2f, %.2f, %.2f", position.x, position.y, position.z))"
        worker.async { [weak self] in
            guard let self else { return }
            let result = self.backend.processFrame(frame, sessionID: currentSession,
                frameID: currentFrame, target: selectedTarget, personalName: personal, enrollment: enrollment)
            DispatchQueue.main.async {
                self.busy = false
                // A completed SQLite save remains real even if capture/tracking stopped meanwhile.
                if enrollment != 0 && result.status == "enrolled" {
                    self.refreshSavedState()
                    if self.enrollmentRequest == captureRequest && self.personalName.trimmingCharacters(in: .whitespacesAndNewlines) == personal {
                        self.enrollNextFrame = 0
                        self.enrollmentMessage = result.message
                    }
                }
                guard self.generation == token, self.running,
                      (self.mode == .describe) == describing,
                      describing || (self.target == selectedTarget &&
                          self.personalName.trimmingCharacters(in: .whitespacesAndNewlines) == personal) else { return }
                // A normal frame submitted before the tap must not overwrite capture feedback.
                if enrollment == 0 && self.enrollNextFrame != 0 { return }
                if enrollment != 0 {
                    guard self.enrollmentRequest == captureRequest else { return }
                    self.lastResultAt = Date()
                    self.enrollmentMessage = result.message
                    self.message = result.message
                    self.spokenGuidance = Phrase.spoken(native: result.message)
                    if result.status == "enrollmentPending" && ProcessInfo.processInfo.systemUptime < self.enrollmentDeadline {
                        self.feedback.say(Phrase.spoken(native: result.message), priority: .routine)
                        return // Keep the same request pending for another frame.
                    }
                    self.enrollNextFrame = 0
                    if result.status == "enrollmentPending" {
                        self.enrollmentMessage = "No view saved: " + result.message + " Tap Save enrollment view to retry."
                    }
                    self.feedback.say(Phrase.spoken(native: self.enrollmentMessage))
                    return
                }
                guard enrollment != 0 || Date().timeIntervalSince(submittedAt) <= 2 else {
                    // A stale result is discarded; cues stop and the watchdog reports a lasting pause.
                    self.message = "Guidance paused. Waiting for a fresh result."
                    self.spokenGuidance = "Paused. Waiting for camera."
                    self.feedback.stopCues()
                    return
                }
                guard let latest = self.session.currentFrame else { return }
                let latestSpatialReady: Bool
                if case .normal = latest.camera.trackingState { latestSpatialReady = true } else { latestSpatialReady = false }
                if case .notAvailable = latest.camera.trackingState { return }
                // Never deliver a spatial result across loss or recovery of alignment.
                guard spatialReady == latestSpatialReady else { return }
                self.diagnostics = details
                self.lastResultAt = Date()
                if latestSpatialReady && result.doorWorld.count == 3 {
                    self.world.observeDoor(MapPoint(x: result.doorWorld[0].doubleValue,
                        y: result.doorWorld[1].doubleValue, z: result.doorWorld[2].doubleValue),
                        width: result.doorWidth, now: Date().timeIntervalSince1970)
                    self.doorStatus = "Door candidate observed. Stable matches near mapped walls are saved automatically."
                } else { self.doorStatus = "Learning available doors in the background." }
                if result.status != "searching" || describing { self.roomSearch.pause() }
                if let warning = self.wallWarning, latestSpatialReady, result.status != "hazard" {
                    if !describing {
                        let range = result.distanceMeters.isFinite && result.distanceMeters >= 0 ? result.distanceMeters : nil
                        self.handleFindResult(result, frame: latest, distance: range,
                                              personal: personal, target: selectedTarget)
                    }
                    self.message = warning
                    self.spokenGuidance = "Wall nearby. Stop."
                    self.feedback.hazard(self.spokenGuidance, speak: self.mode == .describe)
                    return
                }
                if enrollment != 0 || Date().timeIntervalSince(self.lastListRefresh) >= 3 { self.refreshSavedState() }
                let now = ProcessInfo.processInfo.systemUptime
                let items = result.scene.compactMap { object -> SceneItem? in
                    guard let direction = CueDirection(word: object.direction) else { return nil }
                    let measured = object.distanceMeters.isFinite && object.distanceMeters >= 0
                    return SceneItem(category: object.category, direction: direction,
                                     distance: measured ? object.distanceMeters : nil)
                }
                self.scene = items
                self.narrator.observe(items, now: now)
                let distance = result.distanceMeters.isFinite && result.distanceMeters >= 0 ? result.distanceMeters : nil
                switch result.status {
                case "unavailable", "invalidFrame":
                    // No cues on a failed frame; "Paused" is spoken only if failures continue.
                    self.message = result.message
                    self.spokenGuidance = Phrase.spoken(native: result.message)
                    self.feedback.stopCues()
                    self.statusAnnouncer.update("Paused.", now: now)
                    self.speakDueStatus()
                    return
                case "hazard":
                    if !describing {
                        self.handleFindResult(result, frame: latest, distance: distance,
                                              personal: personal, target: selectedTarget)
                    }
                    self.statusAnnouncer.update(nil, now: now)
                    self.message = result.message
                    self.spokenGuidance = Phrase.hazard(native: result.message)
                    self.feedback.hazard(self.spokenGuidance, speak: self.mode == .describe)
                default:
                    if latestSpatialReady { self.statusAnnouncer.update(nil, now: now) }
                    if enrollment != 0 {
                        // The answer to a button press: always say whether the view was saved.
                        self.message = result.message
                        self.feedback.say(Phrase.spoken(native: result.message))
                    } else if describing {
                        self.message = Phrase.display(items)
                        self.spokenGuidance = ""
                        if self.autoDescribe, let next = self.narrator.next(now: now, limit: 1),
                           self.feedback.say(next.text, key: next.text, priority: .routine) {
                            self.narrator.markSpoken(next.categories, now: now)
                        }
                    } else {
                        self.handleFindResult(result, frame: latest, distance: distance,
                                              personal: personal, target: selectedTarget)
                    }
                }
            }
        }
    }

    private func beacon(toward goal: MapPoint, frame: ARFrame, allowArrival: Bool = true) -> ProximityCue {
        let here = point(frame), pose = frame.camera.transform
        let dx = goal.x - here.x, dz = goal.z - here.z
        let right = dx * Double(pose.columns.1.x) + dz * Double(pose.columns.1.z)
        let forward = -(dx * Double(pose.columns.2.x) + dz * Double(pose.columns.2.z))
        let range = here.distance(goal)
        let pattern: BeaconPattern = allowArrival && range < 0.65 ? .arrived : forward < -0.1 ? .turnAround : .target
        let side: CueDirection = abs(right) < max(0.15, 0.3 * max(forward, 0)) ? .ahead : right < 0 ? .left : .right
        return ProximityCue(direction: side, distance: range, pattern: pattern)
    }

    private func handleFindResult(_ result: NavigatorResult, frame: ARFrame, distance: Double?,
                                  personal: String, target selectedTarget: String) {
        guard result.status == "found" || result.status == "searching" || result.status == "hazard" else {
            feedback.stopCues()
            message = result.message
            spokenGuidance = Phrase.spoken(native: result.message)
            feedback.say(spokenGuidance, priority: .routine) // Enrollment/errors, not navigation.
            return
        }
        guard case .normal = frame.camera.trackingState else { feedback.stopCues(); return }
        func mapPoint(_ coordinates: [NSNumber]) -> MapPoint? {
            guard coordinates.count == 3 else { return nil }
            return MapPoint(x: coordinates[0].doubleValue, y: coordinates[1].doubleValue, z: coordinates[2].doubleValue)
        }
        var candidates: [MapPoint] = []
        if !personal.isEmpty {
            if !result.targetDirection.isEmpty, let seen = mapPoint(result.targetWorld) {
                candidates = [seen]
                targetLock.reset() // A recognized personal identity may have moved.
                world.observe(item: "personal:" + personal, point: seen, now: Date().timeIntervalSince1970)
                if Date().timeIntervalSince(lastWorldWrite) > 10 { persistWorld() }
                nearbySearch.reset()
            }
        } else if canonicalCategory(selectedTarget) == "door" {
            // Center depth can see through an opening: retain the jamb-based projection.
            candidates = mapPoint(result.doorWorld).map { [$0] } ?? []
        } else {
            candidates = result.scene.filter { canonicalCategory($0.category) == canonicalCategory(selectedTarget) }
                .sorted { $0.confidence > $1.confidence }.compactMap { mapPoint($0.world) }
        }
        let key = personal.isEmpty ? "category:" + canonicalCategory(selectedTarget) : "personal:" + personal
        let locked = targetLock.update(key: key, space: sessionID, candidates: candidates)
        var cue: ProximityCue
        if let locked {
            switch lockedNavigator.next(from: point(frame), target: locked, memory: world) {
            case .direct(let goal): cue = beacon(toward: goal, frame: frame)
            case .doorway(let goal, _): cue = beacon(toward: goal, frame: frame, allowArrival: false)
            case .nearby: cue = ProximityCue(direction: .ahead, distance: 0, pattern: .arrived)
            case .blocked: cue = ProximityCue(direction: .ahead, distance: nil, pattern: .blocked)
            }
            message = "Following the selected object's last measured position."
        } else if !result.targetDirection.isEmpty {
            // Without measured depth, give camera-relative cues but invent no remembered point.
            cue = ProximityCue(direction: CueDirection(word: result.targetDirection) ?? .ahead, distance: distance)
            message = result.message
        } else {
            let guidance = routeGuidance(frame, nativeTarget: result.targetWorld)
            message = guidance.display
            if let goal = routeWaypoint { cue = beacon(toward: goal, frame: frame, allowArrival: false) }
            else { cue = ProximityCue(direction: .ahead, distance: nil, pattern: routeArrived ? .arrived : .searching) }
        }
        switch cue.pattern {
        case .target: spokenGuidance = cue.direction == .left ? "Turn left." : cue.direction == .right ? "Turn right." : "Ahead."
        case .turnAround: spokenGuidance = "Target behind you. Turn around."
        case .arrived: spokenGuidance = "At the target area."
        case .blocked: spokenGuidance = "Path blocked."
        case .searching: spokenGuidance = "Searching. Look around."
        case .trackingLost: spokenGuidance = "Tracking paused."
        }
        feedback.updateProximity(cue)
    }

    func sessionWasInterrupted(_ session: ARSession) {
        stop(reason: "Camera interrupted. Start again when ready.")
        feedback.say("Camera interrupted. Stopped.")
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        stop(reason: "AR session failed: \(error.localizedDescription). Try starting again.")
        feedback.say("Camera error. Stopped.")
    }
}
