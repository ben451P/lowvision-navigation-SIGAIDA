import Foundation
@main struct FeedbackTests {
    static func main() {
        // Speech gate: routine speech never interrupts and leaves a short silence first.
        var gate = SpeechGate()
        precondition(gate.allow(key: "chair", priority: .routine, speaking: false, silentFor: 99, now: 0))
        precondition(!gate.allow(key: "door", priority: .routine, speaking: true, silentFor: 0, now: 1))
        precondition(!gate.allow(key: "door", priority: .routine, speaking: false, silentFor: 0.2, now: 2))
        precondition(gate.allow(key: "door", priority: .routine, speaking: false, silentFor: 0.4, now: 3))
        // The same routine phrase is not repeated within 10 seconds.
        precondition(!gate.allow(key: "door", priority: .routine, speaking: false, silentFor: 5, now: 8))
        precondition(gate.allow(key: "door", priority: .routine, speaking: false, silentFor: 5, now: 13.5))
        // Hazards interrupt; the same hazard is not repeated within 3 seconds; a new one is.
        precondition(gate.allow(key: "chair hazard", priority: .hazard, speaking: true, silentFor: 0, now: 14))
        precondition(!gate.allow(key: "chair hazard", priority: .hazard, speaking: true, silentFor: 0, now: 15))
        precondition(gate.allow(key: "table hazard", priority: .hazard, speaking: true, silentFor: 0, now: 15.5))
        precondition(gate.allow(key: "chair hazard", priority: .hazard, speaking: false, silentFor: 2, now: 17.5))
        // Answers to the user always speak.
        precondition(gate.allow(key: "repeat", priority: .answer, speaking: true, silentFor: 0, now: 18))
        precondition(gate.allow(key: "repeat", priority: .answer, speaking: true, silentFor: 0, now: 18.1))
        gate.reset()
        precondition(gate.allow(key: "door", priority: .routine, speaking: false, silentFor: 99, now: 19))

        precondition(Phrase.hazard(native: "Caution: wall or mapped surface very close. Pause and check your surroundings.") == "Wall nearby. Stop.")
        precondition(Phrase.spoken(native: "Ready to enroll my keys. Show one keys and tap Save enrollment view.") == "Save a view to enroll.")
        precondition(Phrase.spoken(native: "Waiting to detect one bottle. Hold the object clearly in view.") == "Show one item. Hold steady.")
        // Short phrases.
        precondition(Phrase.distance(0.6) == "0.6 meters")
        precondition(Phrase.distance(0.96) == "1 meter")
        precondition(Phrase.distance(1.46) == "1.5 meters")
        precondition(Phrase.distance(1.5) == "2 meters")
        precondition(Phrase.distance(2.4) == "2 meters")
        precondition(Phrase.distance(0.01) == "0.1 meters")
        precondition(Phrase.found("keys", direction: .left, distance: 2.1) == "Keys left, 2 meters.")
        precondition(Phrase.found("my keys", direction: .ahead, distance: nil) == "My keys ahead.")
        precondition(Phrase.hazard(native: "Caution: chair center, nearby. Pause and check your surroundings.") == "Chair ahead. Stop.")
        precondition(Phrase.hazard(native: "Caution: dining table left, estimated nearby. Pause.") == "Dining table left. Stop.")
        precondition(Phrase.hazard(native: "unexpected") == "Obstacle ahead. Stop.")
        precondition(Phrase.spoken(native: "Saved a view of keys. Capture 3–5 different views.") == "View saved.")
        precondition(Phrase.spoken(native: "Saved a lookalike for keys.") == "Lookalike saved.")
        precondition(Phrase.spoken(native: "Enter a personal item name first.") == "Enter a personal item name first.")
        precondition(Phrase.key("Keys left, 2.1 meters.", distance: 2.1) == Phrase.key("Keys left, 2.4 meters.", distance: 2.4))
        precondition(Phrase.key("Keys left, 2.1 meters.", distance: 2.1) != Phrase.key("Keys left, 1.2 meters.", distance: 1.2))

        // Scene wording: straight ahead first, then nearest; groups of one type counted.
        let chair = SceneItem(category: "chair", direction: .ahead, distance: 2.1)
        let farChair = SceneItem(category: "chair", direction: .right, distance: 3.4)
        let door = SceneItem(category: "door", direction: .left, distance: nil)
        let person = SceneItem(category: "person", direction: .right, distance: 1.2)
        precondition(Phrase.summary([]) == Phrase.nothingInView)
        precondition(Phrase.summary([person, chair, door]) == "Chair ahead, 2 meters. Person right, 1.2 meters. Door left.")
        precondition(Phrase.summary([chair, farChair]) == "2 chairs, nearest ahead, 2 meters.")
        precondition(Phrase.summary([person, chair, door], limit: 1) == "Chair ahead, 2 meters. 2 more.")
        precondition(Phrase.display([chair, door]) == "Chair ahead, 2.1 meters\nDoor left")
        precondition(Phrase.groups([SceneItem(category: "mug", direction: .left, distance: nil),
                                    SceneItem(category: "mug", direction: .right, distance: 1)])[0].nearest.direction == .right)

        // Narrator: an object is described once it is confirmed, then only when it changes.
        var narrator = SceneNarrator()
        narrator.observe([chair], now: 0)
        precondition(narrator.next(now: 0) == nil) // One sighting may be a mistake.
        narrator.observe([chair], now: 0.3)
        let first = narrator.next(now: 0.3)
        precondition(first?.text == "Chair ahead, 2 meters." && first?.categories == ["chair"])
        narrator.markSpoken(["chair"], now: 0.3)
        narrator.observe([chair], now: 0.6)
        precondition(narrator.next(now: 0.6) == nil) // Unchanged: silence.
        let movedLeft = SceneItem(category: "chair", direction: .left, distance: 2.0)
        narrator.observe([movedLeft], now: 3)
        precondition(narrator.next(now: 3) == nil) // Changed, but described too recently.
        narrator.observe([movedLeft], now: 6)
        narrator.observe([movedLeft], now: 9)
        precondition(narrator.next(now: 9)?.text == "Chair left, 2 meters.")
        narrator.markSpoken(["chair"], now: 9)
        // Several new objects: at most two per phrase, straight ahead first.
        narrator.observe([movedLeft, person, door, SceneItem(category: "mug", direction: .ahead, distance: 0.8)], now: 9.5)
        narrator.observe([movedLeft, person, door, SceneItem(category: "mug", direction: .ahead, distance: 0.8)], now: 9.8)
        let batch = narrator.next(now: 9.8)
        precondition(batch?.text == "Mug ahead, 0.8 meters. Person right, 1.2 meters.", batch?.text ?? "nil")
        narrator.markSpoken(batch!.categories, now: 9.8)
        precondition(narrator.next(now: 9.8)?.categories == ["door"])
        // Out of view for more than 5 seconds: described again when it returns.
        narrator.observe([], now: 16)
        narrator.observe([chair], now: 16.2)
        narrator.observe([chair], now: 16.4)
        precondition(narrator.next(now: 16.4)?.categories == ["chair"])
        narrator.reset()
        narrator.observe([chair], now: 20)
        precondition(narrator.next(now: 20) == nil)

        // Status: spoken only after it lasts 2 seconds, then not again for 15.
        var status = StatusAnnouncer()
        status.update("Move slower.", now: 0)
        precondition(status.due(now: 1) == nil)
        precondition(status.due(now: 2.1) == "Move slower.")
        status.markSpoken("Move slower.", now: 2.1)
        precondition(status.due(now: 5) == nil)
        status.update(nil, now: 6)
        precondition(status.due(now: 8) == nil)
        status.update("Move slower.", now: 9)
        precondition(status.due(now: 12) == nil) // Still cooling down.
        precondition(status.due(now: 17.2) == "Move slower.")
        status.update("Paused.", now: 18)
        status.update("Paused.", now: 19) // Repeating the same status keeps its start time.
        precondition(status.due(now: 20.1) == "Paused.")

        // Feet are a wording change only; meters pass through untouched.
        precondition(DistanceUnit.feet.apply(to: "person ahead, 2.1 meters.") == "person ahead, 7 feet.")
        precondition(DistanceUnit.feet.apply(to: "keys detected left, about 0.2 meters away.") == "keys detected left, about 1 foot away.")
        precondition(DistanceUnit.feet.apply(to: "None within 5 meters, then 12.5 meters.") == "None within 16 feet, then 41 feet.")
        precondition(DistanceUnit.feet.apply(to: Phrase.found("mug", direction: .ahead, distance: 0.96)) == "Mug ahead, 3 feet.")
        precondition(DistanceUnit.feet.apply(to: "parameters stay") == "parameters stay")
        precondition(DistanceUnit.meters.apply(to: "2.1 meters") == "2.1 meters")

        // Proximity cues follow the same left/ahead/right words as speech.
        let left = ProximityCue.parse("mug detected left, about 2.0 meters away.", distance: 2)
        precondition(left == ProximityCue(direction: .left, distance: 2))
        precondition(ProximityCue.parse("My detected keys detected right, distance unavailable.", distance: nil)?.direction == .right)
        precondition(ProximityCue.parse("Searching for mug.", distance: nil) == nil)
        precondition(ProximityCue.parse("Caution: chair center, nearby.", distance: 1) == nil)
        precondition(ProximityCue(direction: .ahead, distance: 0.2).interval < ProximityCue(direction: .ahead, distance: 2).interval)
        precondition(ProximityCue(direction: .ahead, distance: 30).interval == 1.2)
        precondition(ProximityCue(direction: .ahead, distance: 0).interval == 0.2)
        precondition(ProximityCue(direction: .ahead, distance: nil).interval == 0.8)
        let directional = [CueDirection.left, .ahead, .right].map { ProximityCue(direction: $0, distance: 0) }
        precondition(Set(directional.map { $0.tones }).count == 3)
        for cue in directional { precondition(cue.interval > Double(cue.tones.count) * 0.12) }
        let states: [BeaconPattern] = [.searching, .turnAround, .arrived, .blocked, .trackingLost]
        let patterns = directional.map { $0.tones } + states.map { ProximityCue(direction: .ahead, distance: nil, pattern: $0).tones }
        precondition(Set(patterns).count == patterns.count)
        precondition(ProximityCue(direction: .left, distance: 0.5).intensity > ProximityCue(direction: .left, distance: 3).intensity)
        precondition(CueDirection.left.pan < 0 && CueDirection.right.pan > 0 && CueDirection.ahead.pan == 0)
        precondition(CueDirection(word: "center") == .ahead && CueDirection(word: "up") == nil)
        precondition(SpeechSpeed.normal.rate == 0.5 && SpeechSpeed.allCases.map(\.rate) == SpeechSpeed.allCases.map(\.rate).sorted())
        print("Speech passed: no overlap for routine speech, hazard and answer priority, short phrases, scene narration, status debounce, units and proximity cues.")
    }
}
