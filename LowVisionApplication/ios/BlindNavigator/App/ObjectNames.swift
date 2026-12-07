import Foundation

/// Name matching shared by the object search list and Siri. Foundation-only so it can be
/// tested on a Mac (see tests/object_names_tests.swift).
enum ObjectNames {
    /// Everyday words for detector categories. Only unambiguous equivalents: a synonym
    /// never widens what the detector looks for, it only finds the right category.
    static let synonyms: [String: [String]] = [
        "phone": ["cell phone", "mobile phone", "smartphone", "iPhone"],
        "eyeglasses": ["glasses", "reading glasses", "spectacles"],
        "water bottle": ["bottle"],
        "mug": ["cup", "coffee mug", "coffee cup"],
        "keys": ["key", "car keys", "house keys"],
        "shoes": ["shoe", "sneakers", "trainers"],
        "trash can": ["trash", "bin", "garbage can", "wastebasket"],
        "stairs": ["staircase", "steps"],
        "elevator": ["lift"],
        "bicycle": ["bike"],
        "crosswalk": ["pedestrian crossing", "zebra crossing"],
        "traffic cone": ["cone"],
        "curb": ["kerb"],
        "backpack": ["rucksack"],
        "wallet": ["billfold"],
    ]

    static func synonyms(for name: String) -> [String] { synonyms[name.lowercased()] ?? [] }

    /// "Trash can" for display; stored labels stay lowercase.
    static func displayName(_ name: String) -> String {
        name.prefix(1).uppercased() + name.dropFirst()
    }

    /// Lowercased words without punctuation or a leading "my", "the", "a" or "an".
    static func normalized(_ text: String) -> String {
        var words = text.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
        while let first = words.first, words.count > 1, ["my", "the", "a", "an", "our", "your"].contains(first) {
            words.removeFirst()
        }
        return words.joined(separator: " ")
    }

    static func singular(_ word: String) -> String {
        if word.hasSuffix("es"), ["ss", "x", "ch", "sh"].contains(where: { word.dropLast(2).hasSuffix($0) }) {
            return String(word.dropLast(2))
        }
        if word.hasSuffix("s"), !word.hasSuffix("ss"), word.count > 3 { return String(word.dropLast()) }
        return word
    }

    /// 3: exact name, 2: same apart from plural, 1: all of one side's words appear in the other, 0: no match.
    static func score(_ query: String, name: String) -> Int {
        let q = normalized(query).split(separator: " ").map { singular(String($0)) }
        guard !q.isEmpty else { return 0 }
        var best = 0
        for candidate in [name] + synonyms(for: name) {
            if normalized(candidate) == normalized(query) { return 3 }
            let n = normalized(candidate).split(separator: " ").map { singular(String($0)) }
            if n == q { best = max(best, 2) }
            else if !n.isEmpty, Set(n).isSubset(of: Set(q)) || Set(q).isSubset(of: Set(n)) { best = max(best, 1) }
        }
        return best
    }

    static func matches(_ query: String, name: String) -> Bool { score(query, name: name) > 0 }

    /// Matching names, best first; ties keep their original order.
    static func rank(_ query: String, names: [String]) -> [String] {
        struct Scored { let index: Int; let name: String; let score: Int }
        var scored: [Scored] = []
        for (index, name) in names.enumerated() {
            let value = score(query, name: name)
            if value > 0 { scored.append(Scored(index: index, name: name, score: value)) }
        }
        scored.sort { a, b in a.score != b.score ? a.score > b.score : a.index < b.index }
        return scored.map { $0.name }
    }
}
