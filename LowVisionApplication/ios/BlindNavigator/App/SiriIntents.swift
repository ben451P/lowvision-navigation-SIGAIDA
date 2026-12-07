import AppIntents
import Foundation

// Siri, Shortcuts, the Action button and Back Tap all use these App Shortcuts.
// They need no setup or Siri entitlement: phrases work as soon as the app is installed.
// Siri may process the spoken request per the user's Siri settings; the app itself
// still makes no network requests.

/// Something the app can look for: a detector category or an enrolled personal item.
struct FindableObject: AppEntity, Hashable {
    static var typeDisplayRepresentation = TypeDisplayRepresentation(name: "Object")
    static var defaultQuery = FindableObjectQuery()

    /// "category:<label>" or "personal:<name>".
    let id: String
    let name: String
    let category: String
    var isPersonal: Bool { id.hasPrefix("personal:") }

    var displayRepresentation: DisplayRepresentation {
        DisplayRepresentation(
            title: LocalizedStringResource(stringLiteral: name),
            subtitle: isPersonal ? LocalizedStringResource(stringLiteral: "Your \(category)") : nil,
            synonyms: isPersonal ? [] : ObjectNames.synonyms(for: name).map { LocalizedStringResource(stringLiteral: $0) })
    }
}

struct FindableObjectQuery: EntityStringQuery {
    func entities(for identifiers: [FindableObject.ID]) async throws -> [FindableObject] {
        let all = FindableCatalog.all()
        return identifiers.compactMap { id in all.first { $0.id == id } }
    }

    func suggestedEntities() async throws -> [FindableObject] { FindableCatalog.all() }

    func entities(matching string: String) async throws -> [FindableObject] {
        let all = FindableCatalog.all()
        let ranked = ObjectNames.rank(string, names: all.map(\.name))
        return ranked.compactMap { name in all.first { $0.name == name } }
    }
}

/// Lightweight list for Siri: reading it never loads the neural models.
enum FindableCatalog {
    private static let personalKey = "siri.personalItems"

    static func categories() -> [String] {
        guard let url = Bundle.main.url(forResource: "yoloe-26n-seg.manifest", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let classes = json["classes"] as? [String] else { return [] }
        return classes
    }

    static func personal() -> [(name: String, category: String)] {
        (UserDefaults.standard.array(forKey: personalKey) as? [[String: String]] ?? []).compactMap { row in
            guard let name = row["name"], let category = row["category"] else { return nil }
            return (name, category)
        }
    }

    /// Returns true when the list changed and Siri's vocabulary should be refreshed.
    @discardableResult
    static func storePersonal(_ items: [(name: String, category: String)]) -> Bool {
        let rows = items.map { ["name": $0.name, "category": $0.category] }
        let previous = UserDefaults.standard.array(forKey: personalKey) as? [[String: String]] ?? []
        guard rows != previous else { return false }
        UserDefaults.standard.set(rows, forKey: personalKey)
        return true
    }

    static func all() -> [FindableObject] {
        personal().map { FindableObject(id: "personal:" + $0.name, name: $0.name, category: $0.category) }
            + categories().map { FindableObject(id: "category:" + $0, name: $0, category: $0) }
    }
}

struct FindObjectIntent: AppIntent {
    static var title: LocalizedStringResource = "Find an Object"
    static var description = IntentDescription(
        "Opens Blind Navigator and starts looking for an object or one of your saved personal items with the camera.")
    static var openAppWhenRun = true

    @Parameter(title: "Object", requestValueDialog: IntentDialog("What should Blind Navigator find?"))
    var object: FindableObject

    @MainActor
    func perform() async throws -> some IntentResult {
        // The app speaks its own confirmation once the camera starts.
        NavigatorModel.shared.requestFind(id: object.id)
        return .result()
    }
}

struct DescribeSurroundingsIntent: AppIntent {
    static var title: LocalizedStringResource = "Describe Surroundings"
    static var description = IntentDescription(
        "Opens Blind Navigator and says what is in front of you. No object needs to be chosen.")
    static var openAppWhenRun = true

    @MainActor
    func perform() async throws -> some IntentResult {
        NavigatorModel.shared.requestDescribe()
        return .result()
    }
}

struct StartFindingIntent: AppIntent {
    static var title: LocalizedStringResource = "Start"
    static var description = IntentDescription(
        "Opens Blind Navigator and starts in the mode you used last: describing, or finding your last object.")
    static var openAppWhenRun = true

    @MainActor
    func perform() async throws -> some IntentResult {
        NavigatorModel.shared.requestFind(id: nil)
        return .result()
    }
}

struct StopFindingIntent: AppIntent {
    static var title: LocalizedStringResource = "Stop"
    static var description = IntentDescription("Stops the camera, speech and cues.")

    @MainActor
    func perform() async throws -> some IntentResult & ProvidesDialog {
        guard let model = NavigatorModel.existing, model.running || model.starting else {
            return .result(dialog: "Blind Navigator is already stopped.")
        }
        model.stop(reason: "Stopped.")
        return .result(dialog: "Stopped.")
    }
}

struct RepeatGuidanceIntent: AppIntent {
    static var title: LocalizedStringResource = "Repeat Guidance"
    static var description = IntentDescription("Reads out the latest guidance from Blind Navigator.")

    @MainActor
    func perform() async throws -> some IntentResult & ProvidesDialog {
        guard let model = NavigatorModel.existing else {
            return .result(dialog: "Blind Navigator is not running.")
        }
        return .result(dialog: "\(model.spokenStatus)")
    }
}

struct BlindNavigatorShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: FindObjectIntent(), phrases: [
            "Find \(\.$object) with \(.applicationName)",
            "Find my \(\.$object) with \(.applicationName)",
            "Find \(\.$object) in \(.applicationName)",
            "Find my \(\.$object) in \(.applicationName)",
            "Where is my \(\.$object) in \(.applicationName)",
            "Look for \(\.$object) with \(.applicationName)",
            "Find something with \(.applicationName)"
        ], shortTitle: "Find Object", systemImageName: "magnifyingglass")
        AppShortcut(intent: DescribeSurroundingsIntent(), phrases: [
            "Describe my surroundings with \(.applicationName)",
            "What's around me in \(.applicationName)",
            "What's in front of me in \(.applicationName)",
            "Start describing with \(.applicationName)"
        ], shortTitle: "Describe Surroundings", systemImageName: "eye")
        AppShortcut(intent: StartFindingIntent(), phrases: [
            "Start \(.applicationName)"
        ], shortTitle: "Start", systemImageName: "play.fill")
        AppShortcut(intent: StopFindingIntent(), phrases: [
            "Stop \(.applicationName)"
        ], shortTitle: "Stop", systemImageName: "stop.fill")
        AppShortcut(intent: RepeatGuidanceIntent(), phrases: [
            "Repeat \(.applicationName)",
            "What does \(.applicationName) see",
            "Repeat guidance in \(.applicationName)"
        ], shortTitle: "Repeat Guidance", systemImageName: "speaker.wave.2.fill")
    }

    static var shortcutTileColor: ShortcutTileColor = .navy
}
