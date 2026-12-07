import Foundation

// What to say and when. Foundation-only so it can be tested on a Mac
// (tests/feedback_policy_tests.swift). Rules:
//  - Short phrases: "Chair ahead, 2 meters." Never a paragraph.
//  - Routine speech never interrupts speech; it waits for a short silence or is dropped.
//    The next camera result offers a fresh phrase, so nothing stale is queued.
//  - Only hazards and things the user asked for interrupt.
//  - Objects are described when they appear or clearly change, not on every frame.

/// One object in view, as reported by the native pipeline.
struct SceneItem: Equatable {
    let category: String
    let direction: CueDirection
    let distance: Double? // Meters; nil without trustworthy depth.
}

extension CueDirection {
    init?(word: String) {
        switch word {
        case "left": self = .left
        case "right": self = .right
        case "ahead", "center": self = .ahead
        default: return nil
        }
    }
    var word: String {
        switch self {
        case .left: return "left"
        case .ahead: return "ahead"
        case .right: return "right"
        }
    }
}

/// Distance bands: an object is described again only when its band changes.
enum DistanceBand: Equatable {
    case near, middle, far, unknown
    init(_ meters: Double?) {
        guard let meters else { self = .unknown; return }
        self = meters < 1.5 ? .near : meters < 3 ? .middle : .far
    }
}

/// Several objects of one type, described by the nearest one.
struct SceneGroup: Equatable {
    let category: String
    let count: Int
    let nearest: SceneItem
}

enum Phrase {
    static let nothingInView = "Nothing recognized in view."

    /// "2 meters" from 1.5 m up; "1.2 meters" or "1 meter" below, where precision helps.
    static func distance(_ meters: Double) -> String {
        if meters >= 1.5 { return "\(Int(meters.rounded())) meters" }
        let tenths = max(1, Int((meters * 10).rounded()))
        if tenths == 10 { return "1 meter" }
        return String(format: "%.1f meters", Double(tenths) / 10)
    }

    /// Precise on-screen wording: always one decimal.
    static func preciseDistance(_ meters: Double) -> String {
        String(format: "%.1f meters", meters)
    }

    static func plural(_ category: String) -> String {
        if category == "person" { return "people" }
        return category.hasSuffix("s") ? category : category + "s"
    }

    static func groups(_ items: [SceneItem]) -> [SceneGroup] {
        var order: [String] = []
        var counts: [String: Int] = [:]
        var nearest: [String: SceneItem] = [:]
        for item in items {
            if nearest[item.category] == nil {
                order.append(item.category)
                nearest[item.category] = item
            } else if let d = item.distance, (nearest[item.category]?.distance ?? .infinity) > d {
                nearest[item.category] = item
            }
            counts[item.category, default: 0] += 1
        }
        return order.map { SceneGroup(category: $0, count: counts[$0] ?? 1, nearest: nearest[$0]!) }
    }

    /// Straight ahead first, then nearest; objects without depth last.
    static func ordered(_ groups: [SceneGroup]) -> [SceneGroup] {
        groups.enumerated().sorted { a, b in
            let aAhead = a.element.nearest.direction == .ahead, bAhead = b.element.nearest.direction == .ahead
            if aAhead != bAhead { return aAhead }
            let ad = a.element.nearest.distance ?? .infinity, bd = b.element.nearest.distance ?? .infinity
            if ad != bd { return ad < bd }
            return a.offset < b.offset
        }.map(\.element)
    }

    /// "Chair ahead, 2 meters" or "2 chairs, nearest left, 2 meters".
    static func group(_ group: SceneGroup, precise: Bool = false) -> String {
        let item = group.nearest
        var text = group.count > 1
            ? "\(group.count) \(plural(group.category)), nearest \(item.direction.word)"
            : "\(ObjectNames.displayName(group.category)) \(item.direction.word)"
        if let meters = item.distance { text += ", " + (precise ? preciseDistance(meters) : distance(meters)) }
        return text
    }

    /// Spoken summary of the most relevant objects.
    static func summary(_ items: [SceneItem], limit: Int = 4) -> String {
        let all = ordered(groups(items))
        guard !all.isEmpty else { return nothingInView }
        var text = all.prefix(limit).map { group($0) }.joined(separator: ". ") + "."
        if all.count > limit { text += " \(all.count - limit) more." }
        return text
    }

    /// On-screen list, one object type per line, with precise distances.
    static func display(_ items: [SceneItem]) -> String {
        let all = ordered(groups(items))
        guard !all.isEmpty else { return nothingInView }
        return all.map { group($0, precise: true) }.joined(separator: "\n")
    }

    /// A found target: "Keys left, 2 meters."
    static func found(_ label: String, direction: CueDirection, distance meters: Double?) -> String {
        var text = "\(ObjectNames.displayName(label)) \(direction.word)"
        if let meters { text += ", " + distance(meters) }
        return text + "."
    }

    /// Native "Caution: chair center, nearby. Pause and..." becomes "Caution, chair ahead."
    static func hazard(native message: String) -> String {
        if message.hasPrefix("Caution: wall or mapped surface") { return "Wall nearby. Stop." }
        let pattern = #"^Caution: (.+) (left|center|right),"#
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: message, range: NSRange(message.startIndex..., in: message)),
              let name = Range(match.range(at: 1), in: message),
              let side = Range(match.range(at: 2), in: message) else { return "Obstacle ahead. Stop." }
        let direction = message[side] == "center" ? "ahead" : String(message[side])
        return "\(ObjectNames.displayName(String(message[name]))) \(direction). Stop."
    }

    /// Short spoken form of other native messages (enrollment and errors).
    static func spoken(native message: String) -> String {
        if message.hasPrefix("Caution:") { return hazard(native: message) }
        if message.hasPrefix("Ready to enroll") { return "Save a view to enroll." }
        if message.hasPrefix("Waiting to detect") || message.hasPrefix("Waiting for one") { return "Show one item. Hold steady." }
        if message.hasPrefix("More than one") { return "Show only your item." }
        if message.hasPrefix("No view saved") || message.hasPrefix("No view was saved") { return "No view saved. Try again." }
        if message.hasPrefix("Map alignment was skipped") || message.hasPrefix("Restarting live tracking") { return "Restarting tracking." }
        if message.hasPrefix("Saved a view of ") { return "View saved." }
        if message.hasPrefix("Saved a lookalike") { return "Lookalike saved." }
        if message.hasPrefix("Show exactly one object") { return "Show only one of that object." }
        if let end = message.range(of: ". ") { return String(message[..<end.lowerBound]) + "." }
        return message
    }

    /// Repetition key: numbers removed, distance reduced to a band, so jitter is not "new".
    static func key(_ text: String, distance: Double?) -> String {
        let words = text.replacingOccurrences(of: #"\d+(?:\.\d+)?"#, with: "#", options: .regularExpression)
        return words + "|" + String(describing: DistanceBand(distance))
    }
}

enum SpeechPriority: Int, Comparable {
    case routine, answer, hazard
    static func < (a: SpeechPriority, b: SpeechPriority) -> Bool { a.rawValue < b.rawValue }
}

/// Decides whether a phrase may start now.
struct SpeechGate {
    /// Silence required after our last utterance before routine speech starts.
    var routineGap = 0.35
    /// The same routine phrase (by key) is not repeated sooner than this.
    var repeatAfter = 10.0
    private var lastKey = ""
    private var lastStart = -Double.infinity
    private var lastHazardKey = ""
    private var lastHazard = -Double.infinity

    /// - speaking: one of our utterances is still playing.
    /// - silentFor: seconds since our last utterance ended.
    mutating func allow(key: String, priority: SpeechPriority, speaking: Bool,
                        silentFor: Double, now: Double) -> Bool {
        switch priority {
        case .hazard:
            // A new hazard interrupts anything; the same one is not repeated within 3 seconds.
            guard key != lastHazardKey || now - lastHazard >= 3 else { return false }
            lastHazardKey = key
            lastHazard = now
        case .answer:
            break // The user asked for it.
        case .routine:
            guard !speaking, silentFor >= routineGap else { return false }
            guard key != lastKey || now - lastStart >= repeatAfter else { return false }
        }
        lastKey = key
        lastStart = now
        return true
    }

    mutating func reset() { self = SpeechGate() }
}

/// Describes objects when they appear or clearly change, at most every few seconds each.
struct SceneNarrator {
    /// Seconds out of view before an object type counts as new again.
    var forgetAfter = 5.0
    /// Seconds before the same object type may be described again after a change.
    var repeatAfter = 8.0
    /// Results an object type must appear in before it is described, to skip one-frame mistakes.
    var confirmations = 2
    private struct Record {
        var hits = 0
        var lastSeen = 0.0
        var spokenAt: Double?
        var spokenDirection: CueDirection?
        var spokenBand: DistanceBand?
    }
    private var records: [String: Record] = [:]
    private var current: [SceneGroup] = []

    /// Call with every processed result, including empty ones.
    mutating func observe(_ items: [SceneItem], now: Double) {
        records = records.filter { now - $0.value.lastSeen <= forgetAfter }
        current = Phrase.groups(items)
        for group in current {
            var record = records[group.category] ?? Record()
            record.hits += 1
            record.lastSeen = now
            records[group.category] = record
        }
    }

    /// The next phrase worth saying, covering at most `limit` object types.
    func next(now: Double, limit: Int = 2) -> (text: String, categories: [String])? {
        let due = current.filter { group in
            guard let record = records[group.category], record.hits >= confirmations else { return false }
            guard let spokenAt = record.spokenAt else { return true }
            let changed = record.spokenDirection != group.nearest.direction
                || record.spokenBand != DistanceBand(group.nearest.distance)
            return changed && now - spokenAt >= repeatAfter
        }
        let chosen = Array(Phrase.ordered(due).prefix(limit))
        guard !chosen.isEmpty else { return nil }
        return (chosen.map { Phrase.group($0) }.joined(separator: ". ") + ".", chosen.map(\.category))
    }

    mutating func markSpoken(_ categories: [String], now: Double) {
        for category in categories {
            guard var record = records[category], let group = current.first(where: { $0.category == category }) else { continue }
            record.spokenAt = now
            record.spokenDirection = group.nearest.direction
            record.spokenBand = DistanceBand(group.nearest.distance)
            records[category] = record
        }
    }

    mutating func reset() { self = SceneNarrator() }
}

/// Speaks a status (tracking trouble, pauses) only after it lasts, and not again soon.
struct StatusAnnouncer {
    var delay = 2.0
    var cooldown = 15.0
    private var current: String?
    private var since = 0.0
    private var spoken: [String: Double] = [:]

    /// Pass nil when everything is normal.
    mutating func update(_ status: String?, now: Double) {
        if status != current { current = status; since = now }
    }

    func due(now: Double) -> String? {
        guard let current, now - since >= delay,
              now - (spoken[current] ?? -Double.infinity) >= cooldown else { return nil }
        return current
    }

    mutating func markSpoken(_ status: String, now: Double) { spoken[status] = now }
    mutating func reset() { self = StatusAnnouncer() }
}
