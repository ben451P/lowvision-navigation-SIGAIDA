import Foundation

// Pure timing policy: no pending queue of stale camera observations.
// An update skipped while speaking is reconsidered only when a fresh frame arrives.
struct FeedbackPolicy {
    private var lastKey = ""
    private var lastTime = -Double.infinity
    private var lastHazardTime = -Double.infinity
    private var lastWasHazard = false

    mutating func shouldAnnounce(key: String, hazard: Bool, speaking: Bool,
                                now: Double, force: Bool = false) -> Bool {
        let newHazard = hazard && !lastWasHazard && now - lastHazardTime >= 3
        guard force || !speaking || newHazard else { return false }
        guard force || newHazard || key != lastKey || now - lastTime >= 8 else { return false }
        guard force || newHazard || now - lastTime >= (hazard ? 3 : 4) else { return false }
        lastKey = key
        lastTime = now
        lastWasHazard = hazard
        if hazard { lastHazardTime = now }
        return true
    }

    mutating func reset() { self = FeedbackPolicy() }

    static func spokenText(_ message: String) -> String {
        // Keep precise, full guidance on screen. Speak shorter live descriptions.
        if message.hasPrefix("Caution: ") {
            return message.components(separatedBy: ". ").first! + "."
        }
        if message.contains(" detected ") {
            return message.replacingOccurrences(of: " detected ", with: " ")
                .replacingOccurrences(of: "about ", with: "")
                .replacingOccurrences(of: " meters away", with: " meters")
        }
        return message
    }

    static func key(_ message: String, distance: Double?) -> String {
        // Tenths-of-a-meter jitter and elapsed seconds don't create a new announcement.
        let words = message.replacingOccurrences(of: #"\d+(?:\.\d+)?"#,
                                                  with: "#", options: .regularExpression)
        let range = distance.map { $0 < 1.5 ? "near" : $0 < 3 ? "middle" : "far" } ?? "unknown"
        return words + "|" + range
    }
}

#if canImport(UIKit)
import AVFoundation
import CoreHaptics
import UIKit

final class Feedback {
    static var supportsHaptics: Bool { CHHapticEngine.capabilitiesForHardware().supportsHaptics }
    var speechEnabled = true {
        didSet { if !speechEnabled { speech.stopSpeaking(at: .immediate) } }
    }
    var hapticsEnabled = true
    var soundCuesEnabled = !Feedback.supportsHaptics {
        didSet { if !soundCuesEnabled { tone?.stop() } }
    }
    private let speech = AVSpeechSynthesizer()
    private var engine: CHHapticEngine?
    private var tone: AVAudioPlayer?
    private var policy = FeedbackPolicy()
    private var pausedMessage: String?
    private var voiceOverMessage: String?
    private var voiceOverUntil = -Double.infinity
    private var announcementObserver: NSObjectProtocol?

    init() {
        announcementObserver = NotificationCenter.default.addObserver(
            forName: UIAccessibility.announcementDidFinishNotification, object: nil, queue: .main
        ) { [weak self] note in
            guard let self,
                  let text = note.userInfo?[UIAccessibility.announcementStringValueUserInfoKey] as? String,
                  text == self.voiceOverMessage else { return }
            self.voiceOverMessage = nil
            self.voiceOverUntil = -.infinity
        }
    }

    deinit { if let announcementObserver { NotificationCenter.default.removeObserver(announcementObserver) } }

    func announce(_ message: String, hazard: Bool = false, distance: Double? = nil, force: Bool = false) {
        let now = ProcessInfo.processInfo.systemUptime
        let speaking = speech.isSpeaking || (UIAccessibility.isVoiceOverRunning && now < voiceOverUntil)
        guard policy.shouldAnnounce(key: FeedbackPolicy.key(message, distance: distance),
                                    hazard: hazard, speaking: speaking, now: now, force: force) else { return }
        pausedMessage = nil
        if speechEnabled {
            let text = force ? message : FeedbackPolicy.spokenText(message)
            if UIAccessibility.isVoiceOverRunning {
                // Routine announcements queue behind the user's current VoiceOver focus.
                // We keep at most one own announcement outstanding, rather than posting every frame.
                speech.stopSpeaking(at: .immediate)
                voiceOverMessage = text
                voiceOverUntil = now + max(8, Double(text.count) / 10 + 3)
                let value = NSAttributedString(string: text, attributes: [
                    NSAttributedString.Key.accessibilitySpeechQueueAnnouncement: !(hazard || force)
                ])
                UIAccessibility.post(notification: .announcement, argument: value)
            } else {
                // Policy permits interruption only for a new hazard or an explicit Repeat/pause.
                if speech.isSpeaking { speech.stopSpeaking(at: .immediate) }
                activateAudio()
                let utterance = AVSpeechUtterance(string: text)
                utterance.rate = AVSpeechUtteranceDefaultSpeechRate
                speech.speak(utterance)
            }
        }
        // Searching/status messages must not produce misleading target pulses.
        if hazard || message.contains(" detected ") { playCue(hazard: hazard, distance: distance) }
    }

    // Tracking callbacks can arrive 60 times/sec. Cancel old guidance only on transition,
    // then allow the pause explanation to finish instead of restarting it every frame.
    func pauseGuidance(_ message: String) {
        guard pausedMessage != message else { return }
        stop()
        announce(message, force: true)
        pausedMessage = message
    }

    func testCue() { playCue(hazard: false, distance: nil) }

    private func activateAudio() {
        // Guidance should follow media volume, including when the device is in silent mode.
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
        try? session.setActive(true)
    }

    private func playCue(hazard: Bool, distance: Double?) {
        if soundCuesEnabled {
            do {
                activateAudio()
                tone = try AVAudioPlayer(data: Self.cueWave(hazard: hazard))
                tone?.volume = 0.35
                tone?.play()
            } catch { tone = nil }
        }
        guard hapticsEnabled, Self.supportsHaptics else { return }
        do {
            if engine == nil {
                engine = try CHHapticEngine()
                engine?.resetHandler = { [weak self] in
                    DispatchQueue.main.async { self?.engine = nil }
                }
            }
            try engine?.start()
            let count = hazard ? 3 : 1
            let intensity: Float = hazard ? 1 : ((distance ?? 10) < 1.5 ? 0.8 : 0.4)
            let events = (0..<count).map { index in
                CHHapticEvent(eventType: .hapticTransient, parameters: [
                    CHHapticEventParameter(parameterID: .hapticIntensity, value: intensity),
                    CHHapticEventParameter(parameterID: .hapticSharpness, value: hazard ? 1 : 0.4)
                ], relativeTime: Double(index) * 0.18)
            }
            let pattern = try CHHapticPattern(events: events, parameters: [])
            try engine?.makePlayer(with: pattern).start(atTime: CHHapticTimeImmediate)
        } catch { engine = nil }
    }

    private static func cueWave(hazard: Bool) -> Data {
        let rate = 22050, count = hazard ? 3 : 1
        let samples = Int(Double(rate) * Double(count) * 0.18)
        var data = Data()
        func word<T: FixedWidthInteger>(_ value: T) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        data.append(contentsOf: "RIFF".utf8); word(UInt32(36 + samples * 2))
        data.append(contentsOf: "WAVEfmt ".utf8); word(UInt32(16))
        word(UInt16(1)); word(UInt16(1)); word(UInt32(rate)); word(UInt32(rate * 2))
        word(UInt16(2)); word(UInt16(16))
        data.append(contentsOf: "data".utf8); word(UInt32(samples * 2))
        for i in 0..<samples {
            let t = Double(i) / Double(rate)
            let phase = t.truncatingRemainder(dividingBy: 0.18)
            let envelope = phase < 0.1 ? min(1, phase / 0.008) * max(0, (0.1 - phase) / 0.025) : 0
            let value = sin(2 * Double.pi * (hazard ? 880 : 550) * t) * min(1, envelope)
            word(Int16(value * 12000))
        }
        return data
    }

    func stop() {
        speech.stopSpeaking(at: .immediate)
        tone?.stop()
        engine?.stop(completionHandler: nil)
        voiceOverMessage = nil
        voiceOverUntil = -.infinity
        pausedMessage = nil
        policy.reset()
    }
}
#endif
