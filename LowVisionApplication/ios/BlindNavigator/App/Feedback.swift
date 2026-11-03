import AVFoundation
import CoreHaptics
import UIKit

final class Feedback {
    var speechEnabled = true
    var hapticsEnabled = true
    private let speech = AVSpeechSynthesizer()
    private var engine: CHHapticEngine?
    private var lastMessage = ""
    private var lastSpoken = Date.distantPast

    func announce(_ message: String, hazard: Bool = false, distance: Double? = nil, force: Bool = false) {
        guard force || message != lastMessage || Date().timeIntervalSince(lastSpoken) > 8 else { return }
        guard force || hazard || Date().timeIntervalSince(lastSpoken) > 2 else { return }
        lastMessage = message
        lastSpoken = Date()
        if speechEnabled {
            if UIAccessibility.isVoiceOverRunning {
                UIAccessibility.post(notification: .announcement, argument: message)
            } else {
                speech.stopSpeaking(at: .immediate)
                let utterance = AVSpeechUtterance(string: message)
                utterance.rate = AVSpeechUtteranceDefaultSpeechRate
                speech.speak(utterance)
            }
        }
        guard hapticsEnabled, CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        do {
            if engine == nil { engine = try CHHapticEngine() }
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
        } catch { engine = nil } // Text and speech remain available if haptics fail.
    }

    func stop() {
        speech.stopSpeaking(at: .immediate)
        engine?.stop(completionHandler: nil)
        lastMessage = ""
        lastSpoken = .distantPast
    }
}
