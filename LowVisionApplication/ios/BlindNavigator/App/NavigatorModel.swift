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
    @Published var house = HouseMemory()
    @Published var placeName = ""
    @Published var recordingConnection = false
    @Published var routeStatus = "Mark rooms within one saved map, then record the paths between them."
    @Published var doorStatus = "No measured door in view."
    private var latestDoor: MapPoint?
    private var motionWasNormal = false
    private var latestDoorAt = Date.distantPast
    private var connectionStart: String?
    private var recordedSteps: [RouteStep] = []
    private var routeSteps: [RouteStep] = []
    private var routeDestination: String?
    private var routeIndex = 0
    private var lastHouseWrite = Date.distantPast
    @Published var savedItems: [SavedPersonalItem] = []
    @Published var savedLocations: [RememberedLocation] = []
    @Published var rooms: [SavedRoom] = []
    @Published var selectedRoomID = ""
    @Published var roomName = ""
    @Published var memoryStatus = "Name this room and scan its surroundings to save locations."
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
    @Published var personalName = ""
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
    private var enrollNextFrame = 0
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
    private var houseURL: URL {
        roomDirectory.appendingPathComponent(sessionID + ".routes")
    }
    private func persistHouse() {
        do {
            try JSONEncoder().encode(house).write(to: houseURL, options: .atomic)
            lastHouseWrite = Date()
        } catch { routeStatus = "Could not save room connections: \(error.localizedDescription)" }
    }
    func markRoom() {
        guard running, !demoMode, let frame = session.currentFrame,
              case .normal = frame.camera.trackingState else { return }
        let name = placeName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { routeStatus = "Enter the name of the room you are standing in."; return }
        let here = point(frame)
        if house.places.contains(where: { $0.name.lowercased() == name.lowercased() }) {
            routeStatus = "That room already has a recorded position. Use a new name for a different room."
            return
        }
        house.places.append(RoomPlace(id: UUID().uuidString, name: name, point: here))
        persistHouse()
        routeStatus = "Marked \(name). Keep the same session running to connect other rooms."
    }
    func beginConnection() {
        guard running, !demoMode, let frame = session.currentFrame,
              case .normal = frame.camera.trackingState,
              let origin = house.nearest(point(frame), within: 1) else {
            routeStatus = "Stand within one meter of a marked room position to begin recording."
            return
        }
        connectionStart = origin.id
        recordedSteps = [RouteStep(point: origin.point), RouteStep(point: point(frame))]
        recordingConnection = true
        routeSteps = []
        routeDestination = nil
        routeStatus = "Recording from \(origin.name). Walk the route, mark doorways, then finish in the destination room."
    }
    func markDoorway() {
        guard recordingConnection, let frame = session.currentFrame,
              case .normal = frame.camera.trackingState else { return }
        // The user confirms the walkable threshold; a detected door may be closed.
        recordedSteps.append(RouteStep(point: point(frame), doorway: true))
        routeStatus = "Doorway position marked. Continue to the next room."
    }
    func finishConnection() {
        guard recordingConnection, let start = connectionStart,
              let frame = session.currentFrame, case .normal = frame.camera.trackingState else { return }
        let name = placeName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { routeStatus = "Enter the destination room name."; return }
        let here = point(frame)
        let destination: RoomPlace
        if let existing = house.places.first(where: { $0.name.lowercased() == name.lowercased() }) {
            guard existing.id != start, existing.point.distance(here) < 1 else {
                routeStatus = "Finish at the destination room's marked position, not the starting room."
                return
            }
            destination = existing
        } else {
            destination = RoomPlace(id: UUID().uuidString, name: name, point: here)
        }
        guard recordedSteps.contains(where: { $0.doorway }) else {
            routeStatus = "Mark a doorway or connecting opening along this route before finishing."
            return
        }
        if !house.places.contains(where: { $0.id == destination.id }) { house.places.append(destination) }
        recordedSteps.append(RouteStep(point: destination.point))
        house.connections.removeAll { ($0.from == start && $0.to == destination.id) || ($0.to == start && $0.from == destination.id) }
        let edge = RoomConnection(from: start, to: destination.id, steps: recordedSteps)
        house.connections.append(edge)
        recordingConnection = false
        persistHouse()
        routeStatus = "Saved route to \(name): \(String(format: "%.1f", edge.length)) meters along the recorded path. Save the expanded map before stopping."
        saveRoom()
    }
    private func updateConnection(_ frame: ARFrame) {
        guard recordingConnection else { return }
        let here = point(frame)
        if let last = recordedSteps.last {
            if last.point.distance(here) > 2 {
                recordingConnection = false
                routeStatus = "Recording canceled after a position jump. Start the connection again."
                return
            }
            if last.point.distance(here) < 0.5 { return }
        }
        guard recordedSteps.count < 2000 else {
            recordingConnection = false
            routeStatus = "Route is too long. Record shorter room connections."
            return
        }
        recordedSteps.append(RouteStep(point: here))
    }
    private func routeGuidance(_ frame: ARFrame) -> String? {
        guard !recordingConnection else { return nil }
        let identity = personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "category:" + canonicalCategory(target) : "personal:" + personalName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let destination = house.suggestion(item: identity) else { return nil }
        let here = point(frame)
        if routeDestination != destination.id {
            guard let origin = house.nearest(here), let steps = house.route(from: origin.id, to: destination.id) else {
                return "Previously observed in \(destination.name), but no recorded route connects your current location."
            }
            routeSteps = steps
            routeDestination = destination.id
            routeIndex = 0
        }
        while routeIndex < routeSteps.count && here.distance(routeSteps[routeIndex].point) < 0.7 { routeIndex += 1 }
        guard routeIndex < routeSteps.count else {
            if here.distance(destination.point) < 2 { return nil }
            return "Return to the recorded route or stop and restart guidance from a marked room."
        }
        let step = routeSteps[routeIndex]
        let distance = here.distance(step.point)
        guard distance < 2 else { return "You are away from the recorded route. Pause and return to a known waypoint." }
        let delta = SIMD3<Float>(Float(step.point.x - here.x), 0, Float(step.point.z - here.z))
        let camera = frame.camera.transform
        let right = simd_dot(delta, SIMD3(camera.columns.1.x, camera.columns.1.y, camera.columns.1.z))
        let forward = -simd_dot(delta, SIMD3(camera.columns.2.x, camera.columns.2.y, camera.columns.2.z))
        let direction = forward < 0 ? "behind you" : abs(right) < 0.3 * max(forward, 0.1) ? "ahead" : right < 0 ? "to your left" : "to your right"
        let doorSeen = latestDoor.map { $0.distance(step.point) < 1.5 } == true && Date().timeIntervalSince(latestDoorAt) < 2
        let kind = step.doorway ? "doorway waypoint" : "recorded path"
        return "Toward \(destination.name): \(kind) \(direction), \(String(format: "%.1f", distance)) meters."
            + (step.doorway ? (doorSeen ? " Door detected; check that the opening is clear." : " Scan for the doorway and check the opening.") : "")
    }

    func roomLabel(_ id: String) -> String {
        rooms.first(where: { $0.id == id })?.name ?? (id == sessionID && running ? "Current unsaved room" : "Room map unavailable")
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
        roomName = ""
        memoryStatus = "Enter a room name, then start. Existing room memories remain saved."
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
                          let seen = row["seen"] as? Double else { return nil }
                    return RememberedLocation(room: room, identity: identity, category: category, personal: personal, seen: Date(timeIntervalSince1970: seen))
                }
                DispatchQueue.main.async {
                    self.savedItems = items
                    self.savedLocations = locations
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
        guard !name.isEmpty else { memoryStatus = "Enter a room name before saving."; return }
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
                            self.rooms.sort { $0.name < $1.name }
                            self.savingRoom = false
                            if self.generation == token {
                                self.selectedRoomID = id
                                self.activeRoomName = name
                                self.memoryStatus = "Room saved: \(name). Locations can be restored on your next visit."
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
        guard !running, !starting else { return }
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
                activeRoomName = room.name
                memoryStatus = "Restoring \(room.name). Scan the same surroundings until tracking is normal."
            } catch {
                starting = false
                message = "Cannot restore room: \(error.localizedDescription). Choose New room to create a separate map."
                return
            }
        } else {
            sessionID = UUID().uuidString
            activeRoomName = roomName.trimmingCharacters(in: .whitespacesAndNewlines)
            memoryStatus = activeRoomName.isEmpty ? "Locations are being recorded, but name and save a room to restore them later." : "Mapping \(activeRoomName). Scan textured surroundings slowly."
        }
        lastMapSave = Date.distantPast
        motionWasNormal = false
        worker.async { self.backend.resetMotion() }
        do {
            house = FileManager.default.fileExists(atPath: houseURL.path)
                ? try JSONDecoder().decode(HouseMemory.self, from: Data(contentsOf: houseURL)) : HouseMemory()
        } catch {
            house = HouseMemory()
            routeStatus = "Saved routes could not be read: \(error.localizedDescription)"
        }
        routeSteps = []
        routeDestination = nil
        latestDoor = nil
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
        if recordingConnection { routeStatus = "Unfinished connection canceled. Saved connections are unchanged." }
        recordingConnection = false
        if running && !demoMode { persistHouse() }
        generation = UUID() // Invalidate permission callbacks and in-flight results.
        session.pause()
        watchdog?.invalidate()
        watchdog = nil
        running = false
        starting = false
        tracking = "Stopped"
        diagnostics = "No active capture"
        message = reason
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
        guard running, !demoMode, !personalName.isEmpty else { return }
        enrollNextFrame = negative ? 2 : 1
        message = "Hold one target object in view. Capturing enrollment view."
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
        case .normal: tracking = "Tracking normal"
        case .notAvailable: tracking = "Tracking unavailable"
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: tracking = "Move the device more slowly"
            case .insufficientFeatures: tracking = "Point toward a well-lit, textured area"
            case .relocalizing: tracking = "Relocalizing"
            default: tracking = "Initializing tracking"
            }
        }
        guard case .normal = frame.camera.trackingState else {
            if motionWasNormal { worker.async { self.backend.resetMotion() } }
            motionWasNormal = false
            if recordingConnection {
                recordingConnection = false
                routeStatus = "Recording canceled because tracking was lost. Record the connection again."
            }
            routeSteps = []
            routeDestination = nil
            message = "\(tracking). Guidance paused."
            feedback.pauseGuidance(message)
            return
        }
        motionWasNormal = true
        updateConnection(frame)
        if frame.worldMappingStatus == .mapped && Date().timeIntervalSince(lastMapSave) >= 20 && !activeRoomName.isEmpty {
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
        enrollNextFrame = 0
        let resolution = frame.camera.imageResolution
        let position = frame.camera.transform.columns.3
        let details = "Frame \(currentFrame) · \(Int(resolution.width))×\(Int(resolution.height))\nDepth: \(frame.sceneDepth == nil ? "unavailable" : "available")\nPosition (m): \(String(format: "%.2f, %.2f, %.2f", position.x, position.y, position.z))"
        worker.async { [weak self] in
            guard let self else { return }
            let result = self.backend.processFrame(frame, sessionID: currentSession,
                frameID: currentFrame, target: selectedTarget, personalName: personal, enrollment: enrollment)
            DispatchQueue.main.async {
                self.busy = false
                guard self.generation == token, self.running else { return }
                guard enrollment != 0 || Date().timeIntervalSince(submittedAt) <= 2 else {
                    self.message = "Guidance paused. Waiting for a fresh result."
                    self.feedback.pauseGuidance(self.message)
                    return
                }
                guard let latest = self.session.currentFrame,
                      case .normal = latest.camera.trackingState else { return }
                self.diagnostics = details
                self.lastResultAt = Date()
                self.latestDoor = result.doorWorld.count == 3
                    ? MapPoint(x: result.doorWorld[0].doubleValue, y: result.doorWorld[1].doubleValue, z: result.doorWorld[2].doubleValue) : nil
                if self.latestDoor != nil { self.latestDoorAt = Date() }
                self.doorStatus = self.latestDoor == nil ? "No measured door in view. Scan slowly for an exit." : "Door detected. Check whether it is an open passage."
                if result.status == "found", result.targetWorld.count == 3 {
                    let identity = personal.isEmpty ? "category:" + self.canonicalCategory(selectedTarget) : "personal:" + personal
                    self.house.observe(item: identity, position: MapPoint(x: result.targetWorld[0].doubleValue,
                        y: result.targetWorld[1].doubleValue, z: result.targetWorld[2].doubleValue), now: Date().timeIntervalSince1970)
                    if Date().timeIntervalSince(self.lastHouseWrite) > 10 { self.persistHouse() }
                    self.routeDestination = nil
                }
                self.message = result.status == "searching" && enrollment == 0
                    ? (self.routeGuidance(latest) ?? result.message) : result.message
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
