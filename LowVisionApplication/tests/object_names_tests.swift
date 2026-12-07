import Foundation
@main struct ObjectNameTests {
    static func main() {
        // Normalization keeps the words that identify an object.
        precondition(ObjectNames.normalized("  My Trash-Can ") == "trash can")
        precondition(ObjectNames.normalized("the keys") == "keys")
        precondition(ObjectNames.normalized("My") == "my") // never empties a one-word name
        precondition(ObjectNames.singular("keys") == "key")
        precondition(ObjectNames.singular("glasses") == "glass")
        precondition(ObjectNames.singular("shoes") == "shoe")
        precondition(ObjectNames.singular("bus") == "bus")

        // Spoken variants reach the right category.
        precondition(ObjectNames.matches("my keys", name: "keys"))
        precondition(ObjectNames.matches("key", name: "keys"))
        precondition(ObjectNames.matches("glasses", name: "eyeglasses"))
        precondition(ObjectNames.matches("cell phone", name: "phone"))
        precondition(ObjectNames.matches("coffee cup", name: "mug"))
        precondition(ObjectNames.matches("bottle", name: "water bottle"))
        precondition(!ObjectNames.matches("umbrella", name: "keys"))
        precondition(!ObjectNames.matches("", name: "keys"))
        precondition(!ObjectNames.matches("table", name: "traffic cone"))

        // Personal names with possessives still match.
        precondition(ObjectNames.matches("Mom's keys", name: "mom's keys"))
        precondition(ObjectNames.score("mom's keys", name: "mom's keys") == 3)

        // Exact names rank above partial matches.
        let ranked = ObjectNames.rank("car keys", names: ["car", "keys", "umbrella"])
        precondition(ranked == ["keys", "car"], "\(ranked)")
        precondition(ObjectNames.rank("cone", names: ["traffic cone", "chair"]) == ["traffic cone"])
        precondition(ObjectNames.displayName("trash can") == "Trash can")
        print("Object names passed: normalization, plurals, synonyms, possessives and ranking.")
    }
}
