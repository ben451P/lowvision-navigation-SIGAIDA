import Foundation

// Speech timing and wording live in Narration.swift (SpeechGate, SceneNarrator, Phrase).

/// Units for displayed and spoken distances. Native guidance is always produced in meters;
/// this only rewrites the wording, never the measurement or any decision threshold.
enum DistanceUnit: String, CaseIterable, Identifiable {
    case meters, feet
    var id: String { rawValue }
    var title: String { self == .meters ? "Meters" : "Feet" }

    /// "2.1 meters" becomes "7 feet". Whole feet avoid reading out false precision.
    func apply(to message: String) -> String {
        guard self == .feet,
              let regex = try? NSRegularExpression(pattern: #"(\d+(?:\.\d+)?) meters?\b"#) else { return message }
        let text = NSMutableString(string: message)
        for match in regex.matches(in: message, range: NSRange(location: 0, length: text.length)).reversed() {
            guard let meters = Double(text.substring(with: match.range(at: 1))) else { continue }
            let feet = max(1, Int((meters * 3.28084).rounded()))
            text.replaceCharacters(in: match.range, with: feet == 1 ? "1 foot" : "\(feet) feet")
        }
        return text as String
    }
}

/// Speech speeds offered in settings, as AVSpeechUtterance rates (0.5 is the system default).
enum SpeechSpeed: Int, CaseIterable, Identifiable {
    case verySlow, slow, normal, fast, veryFast
    var id: Int { rawValue }
    var title: String {
        switch self {
        case .verySlow: return "Very slow"
        case .slow: return "Slow"
        case .normal: return "Normal"
        case .fast: return "Fast"
        case .veryFast: return "Very fast"
        }
    }
    var rate: Float {
        switch self {
        case .verySlow: return 0.38
        case .slow: return 0.45
        case .normal: return 0.5
        case .fast: return 0.56
        case .veryFast: return 0.62
        }
    }
}

enum CueDirection: Equatable {
    case left, ahead, right
    /// Stereo position of the proximity beep: the same thirds of the camera view the
    /// spoken guidance uses, so sound and speech never disagree.
    var pan: Float {
        switch self {
        case .left: return -0.85
        case .ahead: return 0
        case .right: return 0.85
        }
    }
}

/// Repeating navigation cues for visible and remembered targets.
enum BeaconPattern: Equatable { case target, searching, turnAround, arrived, blocked, trackingLost }

struct ProximityCue: Equatable {
    let direction: CueDirection
    let distance: Double?
    var pattern: BeaconPattern = .target

    /// Reads the native "found" wording: "<label> detected <left|ahead|right>, ...".
    static func parse(_ message: String, distance: Double?) -> ProximityCue? {
        guard let marker = message.range(of: " detected ", options: .backwards) else { return nil }
        let rest = message[marker.upperBound...]
        let direction: CueDirection
        if rest.hasPrefix("left") { direction = .left }
        else if rest.hasPrefix("right") { direction = .right }
        else if rest.hasPrefix("ahead") { direction = .ahead }
        else { return nil }
        return ProximityCue(direction: direction, distance: distance)
    }

    /// Seconds between pulses: about 0.2 s within half a meter, 1.2 s beyond 3.5 m.
    /// Without depth the rate stays constant rather than implying a distance.
    var tones: [Int] {
        switch pattern {
        case .searching: return [330]
        case .turnAround: return [440, 330]
        case .arrived: return [660, 880, 1100]
        case .blocked: return [220, 220]
        case .trackingLost: return [1100, 660, 330]
        case .target:
            switch direction {
            case .left: return [440]
            case .ahead: return [1000]
            case .right: return [660, 660]
            }
        }
    }
    var interval: Double {
        guard pattern == .target else { return pattern == .trackingLost ? 3 : 2 }
        let base = distance.map { min(1.2, max(0.2, $0 / 3)) } ?? 0.8
        return max(base, Double(tones.count) * 0.12 + 0.08)
    }
    var intensity: Float {
        guard let distance else { return 0.5 }
        return Float(max(0.3, min(1, 1 - distance / 4)))
    }
}

#if canImport(UIKit)
import AVFoundation
import CoreHaptics
import UIKit

extension DistanceUnit {
    static var localeDefault: DistanceUnit { Locale.current.measurementSystem == .us ? .feet : .meters }
}

final class Feedback: NSObject, AVSpeechSynthesizerDelegate {
    static var supportsHaptics: Bool { CHHapticEngine.capabilitiesForHardware().supportsHaptics }
    var speechEnabled = true {
        didSet { if !speechEnabled { speech.stopSpeaking(at: .immediate) } }
    }
    var hapticsEnabled = true
    var soundCuesEnabled = !Feedback.supportsHaptics {
        didSet { if !soundCuesEnabled { tone?.stop() } }
    }
    /// Repeating target and navigation-state cues.
    var proximityEnabled = true {
        didSet { if !proximityEnabled { stopProximity() } }
    }
    var speechRate: Float = 0.5
    var distanceUnit = DistanceUnit.meters
    private let speech = AVSpeechSynthesizer()
    private var engine: CHHapticEngine?
    private var tone: AVAudioPlayer?
    private var gate = SpeechGate()
    private var lastSpeechEnded = -Double.infinity
    private var voiceOverMessage: String?
    private var voiceOverUntil = -Double.infinity
    private var announcementObserver: NSObjectProtocol?
    private var engineObserver: NSObjectProtocol?

    // Proximity beacon: one short tone at a time, panned left/right by an audio engine.
    private let audioEngine = AVAudioEngine()
    private let beaconPlayer = AVAudioPlayerNode()
    private var beaconConnected = false
    private var beaconBuffers: [String: AVAudioPCMBuffer] = [:]
    private var proximity: ProximityCue?
    private var proximityUpdated = -Double.infinity
    private var lastPulse = -Double.infinity
    private var proximityHoldUntil = -Double.infinity
    private var proximityTimer: Timer?
    private static let beaconFormat = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1)!

    override init() {
        super.init()
        speech.delegate = self
        announcementObserver = NotificationCenter.default.addObserver(
            forName: UIAccessibility.announcementDidFinishNotification, object: nil, queue: .main
        ) { [weak self] note in
            guard let self,
                  let text = note.userInfo?[UIAccessibility.announcementStringValueUserInfoKey] as? String,
                  text == self.voiceOverMessage else { return }
            self.voiceOverMessage = nil
            self.voiceOverUntil = -.infinity
            self.lastSpeechEnded = ProcessInfo.processInfo.systemUptime
        }
        // A route change (e.g. headphones) stops the engine; the next pulse restarts it.
        engineObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: audioEngine, queue: .main
        ) { [weak self] _ in self?.audioEngine.stop() }
    }

    deinit {
        if let announcementObserver { NotificationCenter.default.removeObserver(announcementObserver) }
        if let engineObserver { NotificationCenter.default.removeObserver(engineObserver) }
    }

    /// Speaks one short phrase if its priority allows it now, and returns whether it was allowed.
    /// Routine phrases never interrupt and are dropped (not queued) when the app is speaking;
    /// answers to the user and hazards interrupt. With speech off, timing still applies so
    /// cues stay in step.
    @discardableResult
    func say(_ text: String, key: String? = nil, priority: SpeechPriority = .answer) -> Bool {
        guard !text.isEmpty else { return false }
        let now = ProcessInfo.processInfo.systemUptime
        let voiceOver = UIAccessibility.isVoiceOverRunning
        let speaking = speechEnabled && (speech.isSpeaking || (voiceOver && now < voiceOverUntil))
        let silentFor = speaking ? 0 : now - lastSpeechEnded
        guard gate.allow(key: key ?? text, priority: priority, speaking: speaking,
                         silentFor: silentFor, now: now) else { return false }
        guard speechEnabled else { return true }
        let spoken = distanceUnit.apply(to: text)
        if voiceOver {
            // VoiceOver reads it in the user's own voice and speed. Routine phrases wait
            // behind whatever VoiceOver is saying; hazards and answers go first.
            speech.stopSpeaking(at: .immediate)
            voiceOverMessage = spoken
            voiceOverUntil = now + max(3, Double(spoken.count) / 12 + 2)
            let value = NSAttributedString(string: spoken, attributes: [
                NSAttributedString.Key.accessibilitySpeechQueueAnnouncement: priority == .routine
            ])
            UIAccessibility.post(notification: .announcement, argument: value)
        } else {
            if speech.isSpeaking { speech.stopSpeaking(at: .immediate) }
            activateAudio()
            let utterance = AVSpeechUtterance(string: spoken)
            utterance.rate = speechRate
            speech.speak(utterance)
        }
        return true
    }

    /// A hazard warning: interrupts speech, pauses proximity beeps and plays three quick cues.
    func hazard(_ phrase: String, speak: Bool = true) {
        let now = ProcessInfo.processInfo.systemUptime
        let accepted = speak ? say(phrase, priority: .hazard) : gate.allow(
            key: phrase, priority: .hazard, speaking: speech.isSpeaking, silentFor: 0, now: now)
        proximityHoldUntil = now + 2
        if accepted {
            if !speak { speech.stopSpeaking(at: .immediate) }
            // An active target beacon must not mask the collision warning.
            stopProximity()
            proximityHoldUntil = ProcessInfo.processInfo.systemUptime + 2
            playCue(hazard: true, distance: nil)
        }
    }

    /// One target cue, used when proximity cues are off.
    func foundCue(distance: Double?) {
        guard !proximityEnabled else { return }
        playCue(hazard: false, distance: distance)
    }

    /// Stops beeps and vibration that imply a live target, but lets current speech finish.
    func stopCues() {
        stopProximity()
        tone?.stop()
    }

    /// Feeds the latest live result to the proximity cue. A missing cue is not an
    /// immediate stop: cues stop if navigation updates stall for 1.5 s.
    func updateProximity(_ cue: ProximityCue?) {
        guard proximityEnabled, let cue else { return }
        proximity = cue
        proximityUpdated = ProcessInfo.processInfo.systemUptime
        guard proximityTimer == nil else { return }
        let timer = Timer(timeInterval: 0.05, repeats: true) { [weak self] _ in self?.proximityTick() }
        RunLoop.main.add(timer, forMode: .common)
        proximityTimer = timer
    }

    func testCue() {
        guard proximityEnabled else { playCue(hazard: false, distance: nil); return }
        // Demonstrate left, ahead and right, each getting closer.
        let samples = [ProximityCue(direction: .left, distance: 2.5),
                       ProximityCue(direction: .ahead, distance: 1.2),
                       ProximityCue(direction: .right, distance: 0.4)]
        for (index, cue) in samples.enumerated() {
            DispatchQueue.main.asyncAfter(deadline: .now() + Double(index) * 0.7) { [weak self] in
                self?.pulse(cue)
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in
            // Leave a live session's beeps alone; otherwise release the engine and audio session.
            guard let self, self.proximityTimer == nil else { return }
            self.stopBeaconAudio()
        }
    }

    private func proximityTick() {
        let now = ProcessInfo.processInfo.systemUptime
        guard proximityEnabled, let cue = proximity, now - proximityUpdated <= 1.5 else {
            stopProximity()
            return
        }
        guard now >= proximityHoldUntil, now - lastPulse >= cue.interval else { return }
        lastPulse = now
        pulse(cue)
    }

    private func pulse(_ cue: ProximityCue) {
        if soundCuesEnabled { playBeacon(cue) }
        if hapticsEnabled && Self.supportsHaptics {
            playHaptic(count: 1, intensity: cue.intensity, sharpness: cue.direction == .ahead ? 0.8 : 0.4)
        }
    }

    private func playBeacon(_ cue: ProximityCue) {
        do {
            if !beaconConnected {
                audioEngine.attach(beaconPlayer)
                audioEngine.connect(beaconPlayer, to: audioEngine.mainMixerNode, format: Self.beaconFormat)
                beaconConnected = true
            }
            if !audioEngine.isRunning {
                activateAudio()
                try audioEngine.start()
            }
            if !beaconPlayer.isPlaying { beaconPlayer.play() }
            beaconPlayer.pan = cue.direction.pan
            // Stay audible under speech without masking it.
            beaconPlayer.volume = speech.isSpeaking ? 0.15 : 0.45
            // Higher pitch when the object is straight ahead.
            beaconPlayer.scheduleBuffer(beaconBuffer(tones: cue.tones),
                                        completionHandler: nil)
        } catch {
            // Audio unavailable (e.g. during a call): speech and vibration continue.
        }
    }

    private func beaconBuffer(tones: [Int]) -> AVAudioPCMBuffer {
        let key = tones.map(String.init).joined(separator: ",")
        if let buffer = beaconBuffers[key] { return buffer }
        let format = Self.beaconFormat
        let duration = Double(tones.count) * 0.12
        let frames = AVAudioFrameCount(format.sampleRate * duration)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        buffer.frameLength = frames
        let samples = buffer.floatChannelData![0]
        for i in 0..<Int(frames) {
            let t = Double(i) / format.sampleRate
            let slot = min(tones.count - 1, Int(t / 0.12))
            let phase = t - Double(slot) * 0.12
            let envelope = phase < 0.06 ? min(1, phase / 0.005) * max(0, (0.06 - phase) / 0.02) : 0
            samples[i] = Float(sin(2 * .pi * Double(tones[slot]) * t) * envelope * 0.6)
        }
        beaconBuffers[key] = buffer
        return buffer
    }

    private func stopProximity() {
        proximityTimer?.invalidate()
        proximityTimer = nil
        proximity = nil
        lastPulse = -.infinity
        proximityHoldUntil = -.infinity
        stopBeaconAudio()
    }

    private func stopBeaconAudio() {
        if beaconConnected { beaconPlayer.stop() }
        if audioEngine.isRunning { audioEngine.stop() }
        releaseAudioSoon(after: 0.3)
    }

    private func activateAudio() {
        // Guidance should follow media volume, including when the device is in silent mode.
        // Voice-prompt mode lowers music and pauses spoken audio (podcasts) while guidance plays,
        // as navigation apps do; other audio returns to normal once guidance is idle.
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .voicePrompt,
                                    options: [.duckOthers, .interruptSpokenAudioAndMixWithOthers])
        } catch {
            try? session.setCategory(.playback, mode: .default, options: [.duckOthers])
        }
        try? session.setActive(true)
    }

    private func releaseAudioSoon(after delay: Double = 0.5) {
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in self?.releaseAudioIfIdle() }
    }

    private func releaseAudioIfIdle() {
        guard !speech.isSpeaking, proximityTimer == nil, !(tone?.isPlaying ?? false),
              !audioEngine.isRunning else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        lastSpeechEnded = ProcessInfo.processInfo.systemUptime
        releaseAudioSoon()
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        lastSpeechEnded = ProcessInfo.processInfo.systemUptime
        releaseAudioSoon()
    }

    private func playCue(hazard: Bool, distance: Double?) {
        if soundCuesEnabled {
            do {
                activateAudio()
                tone = try AVAudioPlayer(data: Self.cueWave(hazard: hazard))
                tone?.volume = 0.35
                tone?.play()
                releaseAudioSoon(after: 1.2)
            } catch { tone = nil }
        }
        guard hapticsEnabled, Self.supportsHaptics else { return }
        playHaptic(count: hazard ? 3 : 1,
                   intensity: hazard ? 1 : ((distance ?? 10) < 1.5 ? 0.8 : 0.4),
                   sharpness: hazard ? 1 : 0.4)
    }

    private func playHaptic(count: Int, intensity: Float, sharpness: Float) {
        do {
            if engine == nil {
                engine = try CHHapticEngine()
                engine?.resetHandler = { [weak self] in
                    DispatchQueue.main.async { self?.engine = nil }
                }
            }
            try engine?.start()
            let events = (0..<count).map { index in
                CHHapticEvent(eventType: .hapticTransient, parameters: [
                    CHHapticEventParameter(parameterID: .hapticIntensity, value: intensity),
                    CHHapticEventParameter(parameterID: .hapticSharpness, value: sharpness)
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
            // A rough low triple buzz is distinct from the clean navigation tones.
            let frequency = hazard ? (Int(phase / 0.015) % 2 == 0 ? 160.0 : 240.0) : 550.0
            let value = sin(2 * Double.pi * frequency * t) * min(1, envelope)
            word(Int16(value * 12000))
        }
        return data
    }

    func stop() {
        speech.stopSpeaking(at: .immediate)
        tone?.stop()
        engine?.stop(completionHandler: nil)
        stopProximity()
        voiceOverMessage = nil
        voiceOverUntil = -.infinity
        gate.reset()
    }
}
#endif
