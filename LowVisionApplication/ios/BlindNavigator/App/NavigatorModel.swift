import ARKit
import AVFoundation
import SwiftUI

// ARSession callbacks and published state use the main queue. Only the synchronous
// companion client runs on worker; at most one ARFrame is retained for processing.
final class NavigatorModel: NSObject, ObservableObject, ARSessionDelegate {
    @Published var companionReplay = false
    @Published var companionURL = "http://127.0.0.1:8765"
    @Published var pairingToken = ""
    @Published var personalName = ""
    @Published var demoMode = true
    @Published var target = "water bottle"
    @Published var running = false
    @Published var starting = false
    @Published var message = "Choose an object, then start."
    @Published var tracking = "Stopped"
    @Published var diagnostics = "No frames captured"
    @Published var needsSettings = false
    @Published var speechEnabled = true { didSet { feedback.speechEnabled = speechEnabled; if !speechEnabled { feedback.stop() } } }
    @Published var hapticsEnabled = true { didSet { feedback.hapticsEnabled = hapticsEnabled } }
    let session = ARSession()
    private let companion = CompanionClient()
    private var enrollNextFrame = false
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
    }

    func start() {
        guard !running, !starting else { return }
        let selected = target.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !selected.isEmpty else { message = "Enter the object you want to find."; repeatGuidance(); return }
        target = selected
        needsSettings = false
        generation = UUID()
        if companionReplay {
            running = true
            sessionID = UUID().uuidString
            frameID = 0
            demoStep = 0
            tracking = "Companion replay · synthetic measurements"
            nextCompanionStep()
            return
        }
        if demoMode {
            running = true
            demoStep = 0
            tracking = "Demo · simulated data"
            diagnostics = "Camera off · no real detections"
            showDemoStep()
            return
        }
        guard ARWorldTrackingConfiguration.isSupported else {
            message = "ARKit is unavailable here. Use Demo mode or a supported iPhone."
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
        sessionID = UUID().uuidString
        frameID = 0
        lastSubmitted = 0
        lastFrameAt = Date()
        lastResultAt = Date()
        running = true
        starting = false
        tracking = "Initializing"
        message = "Move the phone slowly to initialize tracking."
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        watchdog?.invalidate()
        watchdog = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            guard let self, self.running, !self.demoMode else { return }
            if Date().timeIntervalSince(self.lastFrameAt) > 2 {
                self.stop(reason: "Camera frames stopped. Start a new session.")
            } else if Date().timeIntervalSince(self.lastResultAt) > 2,
                      self.tracking == "Tracking normal" {
                self.feedback.stop()
                self.message = "Waiting for fresh backend output. Guidance unavailable."
            }
        }
        repeatGuidance()
    }

    func stop(reason: String = "Stopped. Start when you are ready.") {
        generation = UUID() // Invalidate permission callbacks and in-flight results.
        session.pause()
        watchdog?.invalidate()
        watchdog = nil
        running = false
        starting = false
        tracking = "Stopped"
        diagnostics = "No active capture"
        message = reason
        enrollNextFrame = false
        feedback.stop()
    }

    func repeatGuidance() { feedback.announce(message, force: true) }

    func testSamplePhoto() {
        guard !running, !starting, !busy else { return }
        busy = true
        generation = UUID()
        let token = generation
        let endpoint = companionURL, pairing = pairingToken
        let body: [String: Any] = ["sessionID": UUID().uuidString, "frameID": UInt64(1)]
        message = "Running the real detector on the sample photo…"
        worker.async { [weak self] in
            guard let self else { return }
            let result = self.companion.request(endpoint: endpoint, token: pairing, path: "sample", body: body)
            DispatchQueue.main.async {
                self.busy = false
                guard self.generation == token else { return }
                self.message = result.message
                self.tracking = "Sample photo · camera off"
                self.diagnostics = "Real model inference on the repository sample · no live camera or depth"
                self.feedback.announce(result.message, force: true)
            }
        }
    }

    func enrollView() {
        guard running, !demoMode, !companionReplay, !personalName.isEmpty else { return }
        enrollNextFrame = true
        message = "Hold one target object in view. Capturing enrollment view."
    }

    func nextCompanionStep() {
        guard companionReplay, running, !busy else { return }
        busy = true
        frameID += 1
        let token = generation
        let endpoint = companionURL, pairing = pairingToken
        let body: [String: Any] = ["step": demoStep, "sessionID": sessionID, "frameID": frameID, "target": target]
        demoStep = (demoStep + 1) % 5
        worker.async { [weak self] in
            guard let self else { return }
            let result = self.companion.request(endpoint: endpoint, token: pairing, path: "replay", body: body)
            DispatchQueue.main.async {
                self.busy = false
                guard self.generation == token, self.running else { return }
                self.message = result.message
                self.diagnostics = "Camera off · Mac hazard/localization pipeline · simulated detections and depth"
                self.feedback.announce(result.message, hazard: result.status == "hazard",
                                       distance: result.distanceMeters >= 0 ? result.distanceMeters : nil, force: true)
            }
        }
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
        guard running, !demoMode, !companionReplay else { return }
        lastFrameAt = Date()
        switch frame.camera.trackingState {
        case .normal: tracking = "Tracking normal"
        case .notAvailable: tracking = "Tracking unavailable"
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: tracking = "Move the phone more slowly"
            case .insufficientFeatures: tracking = "Point toward a well-lit, textured area"
            case .relocalizing: tracking = "Relocalizing"
            default: tracking = "Initializing tracking"
            }
        }
        guard case .normal = frame.camera.trackingState else {
            message = "\(tracking). Guidance paused."
            feedback.stop()
            feedback.announce(message)
            return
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
        let endpoint = companionURL, pairing = pairingToken, personal = personalName
        let enrollment = enrollNextFrame
        enrollNextFrame = false
        let resolution = frame.camera.imageResolution
        let position = frame.camera.transform.columns.3
        let details = "Frame \(currentFrame) · \(Int(resolution.width))×\(Int(resolution.height))\nDepth: \(frame.sceneDepth == nil ? "unavailable" : "available")\nPosition (m): \(String(format: "%.2f, %.2f, %.2f", position.x, position.y, position.z))"
        worker.async { [weak self] in
            guard let self else { return }
            let result: NavigatorResult
            if let body = self.companion.capture(frame, sessionID: currentSession, frameID: currentFrame,
                                                  target: selectedTarget, personalName: personal) {
                result = self.companion.request(endpoint: endpoint, token: pairing,
                                               path: enrollment ? "enroll" : "frame", body: body)
            } else {
                result = NavigatorResult()
                result.status = "unavailable"
                result.message = "Camera image could not be encoded."
                result.distanceMeters = -1
            }
            DispatchQueue.main.async {
                self.busy = false
                guard self.generation == token, self.running else { return }
                guard enrollment || Date().timeIntervalSince(submittedAt) <= 2 else {
                    self.feedback.stop()
                    self.message = "Backend response is too old. Guidance unavailable."
                    return
                }
                guard let latest = self.session.currentFrame,
                      case .normal = latest.camera.trackingState else { return }
                self.diagnostics = details
                self.lastResultAt = Date()
                self.message = result.message
                // An unavailable response must cancel prior target feedback.
                if result.status == "unavailable" { self.feedback.stop() }
                if result.status != "unavailable" {
                    let distance = result.distanceMeters.isFinite && result.distanceMeters >= 0 ? result.distanceMeters : nil
                    self.feedback.announce(result.message, hazard: result.status == "hazard", distance: distance)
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
