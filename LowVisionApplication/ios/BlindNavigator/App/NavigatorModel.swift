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

// ARSession callbacks and published state use the main queue. Only the synchronous
// native pipeline runs on worker; at most one ARFrame is retained for processing.
final class NavigatorModel: NSObject, ObservableObject, ARSessionDelegate {
    @Published var world = WorldMemory()
    @Published var routeStatus = "Nearby finding is ready. Geometry is learned in the background."
    @Published var doorStatus = "No measured door in view."
    @Published var clearingCache = false
    private var worldNavigator = WorldNavigator()
    private var nearbySearch = NearbySearch()
    private var roomSearch = GenericRoomSearch()
    @Published var roomSearchStatus = "Room coverage has not started."
    var isPersonalSearch: Bool { !personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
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
        didSet { if personalName != oldValue { enrollmentMessage = "" } }
    }
    @Published var demoMode = false
    @Published var target = "person"
    @Published var running = false
    @Published var starting = false
    @Published var message = "Choose an object, then start."
    @Published var tracking = "Stopped"
    @Published var diagnostics = "No frames captured"
    @Published var needsSettings = false
    @Published var speechEnabled = true { didSet { feedback.speechEnabled = speechEnabled; if !speechEnabled { feedback.stop() } } }
    @Published var hapticsEnabled = true { didSet { feedback.hapticsEnabled = hapticsEnabled } }
    let supportsHaptics = Feedback.supportsHaptics
    @Published var soundCuesEnabled = !Feedback.supportsHaptics { didSet { feedback.soundCuesEnabled = soundCuesEnabled } }
    func testFeedbackCue() { feedback.testCue() }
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
                if ready { self.refreshSavedState() }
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
    private func routeGuidance(_ frame: ARFrame, nativeTarget: [NSNumber]) -> String? {
        guard isPersonalSearch else { return genericRoomGuidance(frame) }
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
                return freshAfterRecovery ? "Searching nearby with the camera. Saved locations are kept, but their coordinates are not aligned yet." : "Searching nearby with the camera. No remembered area is available here yet."
            case .notNearby:
                return "It is probably not nearby. No saved location is usable on this level. Continuing live search."
            case .exhausted:
                return "It is probably not nearby. Its remembered areas have been tried or are blocked. Continuing live search."
            case .area(let target, let next):
                destination = target
                alternative = next
                decision = worldNavigator.next(from: here, target: target, memory: world)
            }
            if case .blocked = decision { nearbySearch.skipCurrent(); worldNavigator.reset(); continue }
            break
        }
        guard let destination else { return "Continuing live search nearby." }
        let introduction = alternative ? "Trying the next likely nearby area. " : ""
        func bearing(to point: MapPoint) -> String {
            let delta = SIMD3<Float>(Float(point.x - here.x), 0, Float(point.z - here.z))
            let camera = frame.camera.transform
            let right = simd_dot(delta, SIMD3(camera.columns.1.x, camera.columns.1.y, camera.columns.1.z))
            let forward = -simd_dot(delta, SIMD3(camera.columns.2.x, camera.columns.2.y, camera.columns.2.z))
            return forward < 0 ? "behind you" : abs(right) < 0.3 * max(forward, 0.1) ? "ahead" : right < 0 ? "to your left" : "to your right"
        }
        let targetSummary = "Predicted object location \(bearing(to: destination)), \(String(format: "%.1f", here.distance(destination))) meters in a straight line. "
        let waypoint: MapPoint
        var prefix: String
        var suffix = ""
        switch decision {
        case .blocked: return "No reachable remembered area is nearby. Continuing live search."
        case .nearby: return introduction + "You are near a likely location. Checking for the object; trying another area if it is not found."
        case .direct(let target):
            waypoint = target
            prefix = "Predicted object location"
            suffix = " The object may have moved."
        case .doorway(let door, let crossing):
            waypoint = door
            prefix = targetSummary + (crossing ? "Through the doorway, if the opening is clear" : "Wall in the target direction. Doorway")
            suffix = crossing ? " Check the opening before passing." : " Check that the door is open when you reach it."
        }
        return introduction + "\(prefix) \(bearing(to: waypoint)), about \(String(format: "%.1f", here.distance(waypoint))) meters." + suffix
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
            return "Searching for \(target). Slowly look around from where you are, holding the camera outward. There is no need to approach walls."
        case .findDoor:
            roomSearchStatus = "Camera sweep completed. Looking for a usable exit."
            return "No \(target) found during this camera sweep. Look for a door to try another room."
        case .doorway(let goal, let crossing):
            roomSearchStatus = "Camera sweep completed; trying an exit."
            return crossing ? "If the opening is clear, continue through the doorway \(direction(goal)) to search another room." : "No \(target) found here. Doorway \(direction(goal)); check that it is open."
        case .enteredRoom:
            roomSearchStatus = "Entered another area; room coverage reset."
            return "Continuing the search for \(target) in the next area."
        }
    }
    func restartRoomSearch() {
        roomSearch.reset()
        roomSearchStatus = "Restarting coverage of the current room."
    }

    func tryNextArea() {
        nearbySearch.skipCurrent()
        worldNavigator.reset()
        message = "Trying the next likely nearby area."
    }
    func retryNearbyAreas() {
        nearbySearch.reset()
        roomSearch.reset()
        worldNavigator.reset()
        message = "Checking remembered nearby areas again."
    }
    func recoverLiveFinding() {
        guard running, !demoMode else { return }
        // Preserve the last aligned memory before giving the camera a fresh origin.
        persistWorld()
        // A fresh AR origin cannot reuse the saved world's positions or obstacle geometry.
        generation = UUID()
        waitingForRelocalization = false
        freshAfterRecovery = true
        session.pause()
        sessionID = UUID().uuidString
        selectedRoomID = ""
        activeRoomName = "" // Do not automatically replace the last good saved environment.
        roomName = "Current surroundings"
        world = WorldMemory()
        nearbySearch.reset()
        roomSearch.reset()
        worldNavigator.reset()
        motionWasNormal = false
        wallProximity.reset()
        wallWarning = nil
        if enrollNextFrame != 0 { enrollmentMessage = "Capture interrupted by tracking restart. Tap Save enrollment view again." }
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
        memoryStatus = "Map alignment was skipped. Live finding is restarting; saved memories are preserved."
        message = memoryStatus
        feedback.pauseGuidance(message)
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
    }
    private func canonicalCategory(_ value: String) -> String {
        switch value { case "water bottle": return "bottle"; case "dining table": return "table"; case "sofa": return "couch"; default: return value }
    }
    func findRemembered(_ location: RememberedLocation) {
        guard !running, !starting else { return }
        personalName = location.personal
        if let category = supportedClasses.first(where: { canonicalCategory($0) == canonicalCategory(location.category) }) { target = category }
        if rooms.contains(where: { $0.id == location.room }) { selectedRoomID = location.room }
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
        let selected = target.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !selected.isEmpty else { message = "Enter the object you want to find."; repeatGuidance(); return }
        target = selected
        needsSettings = false
        generation = UUID()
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
            repeatGuidance()
            return
        }
        if selectedRoomID.isEmpty && !creatingNewEnvironment {
            if let map = targetMapToRestore { selectedRoomID = map.id }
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
        repeatGuidance()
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
                memoryStatus = "Restoring \(room.name) automatically. Live recognition continues while alignment keeps trying."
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
        roomSearch.reset()
        freshAfterRecovery = false
        waitingForRelocalization = config.initialWorldMap != nil
        lastGeometryUpdate = .distantPast
        frameID = 0
        lastSubmitted = 0
        lastFrameAt = Date()
        lastResultAt = Date()
        running = true
        starting = false
        tracking = "Initializing"
        message = "Move the device slowly to initialize tracking."
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        watchdog?.invalidate()
        watchdog = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            guard let self, self.running, !self.demoMode else { return }
            if self.enrollNextFrame != 0 && !self.busy && ProcessInfo.processInfo.systemUptime >= self.enrollmentDeadline {
                self.enrollNextFrame = 0
                self.enrollmentMessage = "No view was saved within 20 seconds. Check the category and lighting, then tap Save enrollment view again."
            }
            if Date().timeIntervalSince(self.lastFrameAt) > 2 {
                self.stop(reason: "Camera frames stopped. Start a new session.")
            } else if Date().timeIntervalSince(self.lastResultAt) > 2,
                      self.tracking == "Tracking normal" {
                self.message = "Guidance paused. Waiting for a fresh result."
                self.feedback.pauseGuidance(self.message)
            }
        }
        repeatGuidance()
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
        feedback.stop()
    }

    func repeatGuidance() { feedback.announce(message, force: true) }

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
                self.feedback.announce(result.message, force: true)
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
        let examples = [
            "Demo: searching for your \(target).",
            "Demo: \(target) is to your left, about 3 meters away.",
            "Demo: \(target) is ahead, about 1 meter away.",
            "Demo hazard: chair ahead. Pause and check your surroundings.",
            "Demo: you reached the target area."
        ]
        message = examples[demoStep]
        feedback.announce(message, hazard: demoStep == 3, distance: demoStep == 2 ? 1 : nil, force: true)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard running, !demoMode else { return }
        lastFrameAt = Date()
        switch frame.camera.trackingState {
        case .normal:
            tracking = "Tracking normal"
            if waitingForRelocalization { memoryStatus = "Saved surroundings aligned. Remembered locations are available." }
            waitingForRelocalization = false
        case .notAvailable: tracking = "Tracking unavailable"
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: tracking = "Move the device more slowly"
            case .insufficientFeatures: tracking = "Point toward a well-lit, textured area"
            case .relocalizing:
                tracking = "Restoring saved coordinates"
                waitingForRelocalization = true
            default: tracking = "Initializing tracking"
            }
        }
        let spatialReady: Bool
        if case .normal = frame.camera.trackingState { spatialReady = true } else { spatialReady = false }
        if !spatialReady {
            if motionWasNormal {
                worker.async { self.backend.resetMotion() }
                feedback.pauseGuidance("Spatial directions paused. Live camera recognition continues while tracking recovers.")
            }
            motionWasNormal = false
            worldNavigator.reset()
            roomSearch.pause()
            wallProximity.reset()
            wallWarning = nil
            if case .notAvailable = frame.camera.trackingState {
                message = "Camera tracking unavailable. Waiting for camera recovery."
                feedback.pauseGuidance(message)
                return
            }
            memoryStatus = waitingForRelocalization
                ? "Live recognition is active. Saved-map alignment keeps trying in the background."
                : "Live recognition is active while spatial tracking initializes."
        } else {
            motionWasNormal = true
            updateGeometry(frame)
            wallWarning = wallProximity.warning(from: point(frame), memory: world, now: frame.timestamp)
            if let wallWarning {
                message = wallWarning
                feedback.announce(wallWarning, hazard: true)
            }
        }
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
        let selectedTarget = target
        let submittedAt = Date()
        let personal = personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        let enrollment = enrollNextFrame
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
                      self.target == selectedTarget,
                      self.personalName.trimmingCharacters(in: .whitespacesAndNewlines) == personal else { return }
                // A normal frame submitted before the tap must not overwrite capture feedback.
                if enrollment == 0 && self.enrollNextFrame != 0 { return }
                if enrollment != 0 {
                    guard self.enrollmentRequest == captureRequest else { return }
                    self.lastResultAt = Date()
                    self.enrollmentMessage = result.message
                    self.message = result.message
                    if result.status == "enrollmentPending" && ProcessInfo.processInfo.systemUptime < self.enrollmentDeadline {
                        self.feedback.announce(result.message)
                        return // Keep the same request pending for another frame.
                    }
                    self.enrollNextFrame = 0
                    if result.status == "enrollmentPending" {
                        self.enrollmentMessage = "No view saved: " + result.message + " Tap Save enrollment view to retry."
                    }
                    self.feedback.announce(self.enrollmentMessage, force: true)
                    return
                }
                guard enrollment != 0 || Date().timeIntervalSince(submittedAt) <= 2 else {
                    self.message = "Guidance paused. Waiting for a fresh result."
                    self.feedback.pauseGuidance(self.message)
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
                if result.status != "searching" { self.roomSearch.pause() }
                if latestSpatialReady, !personal.isEmpty, result.status == "found", result.targetWorld.count == 3 {
                    let identity = "personal:" + personal
                    self.world.observe(item: identity, point: MapPoint(x: result.targetWorld[0].doubleValue,
                        y: result.targetWorld[1].doubleValue, z: result.targetWorld[2].doubleValue), now: Date().timeIntervalSince1970)
                    if Date().timeIntervalSince(self.lastWorldWrite) > 10 { self.persistWorld() }
                    self.worldNavigator.reset()
                    self.nearbySearch.reset()
                }
                self.message = latestSpatialReady && result.status == "searching" && enrollment == 0
                    ? (self.routeGuidance(latest, nativeTarget: result.targetWorld) ?? result.message) : result.message
                if let warning = self.wallWarning, latestSpatialReady {
                    self.message = warning
                    self.feedback.announce(warning, hazard: true)
                    return
                }
                if enrollment != 0 || Date().timeIntervalSince(self.lastListRefresh) >= 3 { self.refreshSavedState() }
                // An unavailable response must cancel prior target feedback.
                if result.status == "unavailable" || result.status == "invalidFrame" { self.feedback.pauseGuidance(result.message) }
                if result.status != "unavailable" && result.status != "invalidFrame" {
                    let distance = result.distanceMeters.isFinite && result.distanceMeters >= 0 ? result.distanceMeters : nil
                    self.feedback.announce(self.message, hazard: result.status == "hazard", distance: distance)
                }
            }
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        stop(reason: "Camera interrupted. Start again when ready.")
        repeatGuidance()
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        stop(reason: "AR session failed: \(error.localizedDescription). Try starting again.")
        repeatGuidance()
    }
}
