import SwiftUI
import AppIntents

/// Searchable list of everything the loaded model can look for, personal items first.
struct ObjectPickerView: View {
    @ObservedObject var model: NavigatorModel
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""

    private var categories: [String] {
        query.isEmpty ? model.supportedClasses : ObjectNames.rank(query, names: model.supportedClasses)
    }
    private var items: [SavedPersonalItem] {
        query.isEmpty ? model.savedItems : model.savedItems.filter { ObjectNames.matches(query, name: $0.name) }
    }

    var body: some View {
        NavigationStack {
            List {
                if model.supportedClasses.isEmpty {
                    Text("The on-device models are still loading. Try again in a moment.")
                }
                if !items.isEmpty {
                    Section("Your personal items") {
                        ForEach(items) { item in
                            let usable = model.canFind(item)
                            let detail = !usable ? "Not available with the loaded model"
                                : item.views == 0 ? "Needs saved views with the current model" : "Your \(item.category)"
                            choiceRow(title: item.name, detail: detail,
                                      selected: model.personalName == item.name) {
                                model.selectItem(item)
                                dismiss()
                            }
                            .disabled(!usable)
                        }
                    }
                }
                Section("Object types") {
                    ForEach(categories, id: \.self) { name in
                        choiceRow(title: ObjectNames.displayName(name), detail: nil,
                                  selected: model.personalName.isEmpty && model.target == name) {
                            model.chooseCategory(name)
                            dismiss()
                        }
                    }
                    if categories.isEmpty && !model.supportedClasses.isEmpty {
                        Text("No object type matches \"\(query)\".")
                    }
                }
            }
            .searchable(text: $query, prompt: "Search, for example keys")
            .navigationTitle("Choose an object")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
            }
        }
    }

    private func choiceRow(title: String, detail: String?, selected: Bool,
                           action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.title3)
                    if let detail { Text(detail).font(.subheadline).foregroundStyle(.secondary) }
                }
                Spacer()
                if selected {
                    Image(systemName: "checkmark").font(.title3.bold()).accessibilityHidden(true)
                }
            }
            .frame(minHeight: 48)
            .contentShape(Rectangle())
        }
        .foregroundStyle(.primary)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

struct PersonalItemsScreen: View {
    @ObservedObject var model: NavigatorModel
    @State private var confirmClear = false
    private var locked: Bool { model.running || model.starting }

    var body: some View {
        Form {
            Section {
                Text("Teach the app one of your own things, such as your keys or your mug, so it finds yours and not any similar object.")
                VStack(alignment: .leading, spacing: 8) {
                    Text("1. Type a name below, for example My keys.")
                    Text("2. Choose its object type below.")
                    Text("3. Press Use this item for finding below, then go back and press Start finding. Keep only that item of its type in view.")
                    Text("4. Press Save a view 3 to 5 times, turning the item a little each time.")
                    Text("5. If a similar object is mistaken for yours, show it and press Save lookalike.")
                }
                .accessibilityElement(children: .combine)
            } header: { Text("How it works") }

            Section {
                TextField("Item name, for example My keys", text: $model.personalName)
                    .textInputAutocapitalization(.sentences)
                    .autocorrectionDisabled()
                    .font(.title3)
                    .accessibilityLabel("Personal item name")
                    .accessibilityHint("Leave empty to find any object of the chosen type.")
                Picker("Object type", selection: $model.target) {
                    ForEach(model.supportedClasses.isEmpty ? [model.target] : model.supportedClasses, id: \.self) { name in
                        Text(ObjectNames.displayName(name)).tag(name)
                    }
                }
                Button("Use this item for finding") { model.usePersonalEntry() }
                    .disabled(model.personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !model.supportedClasses.contains(model.target))
                Text("Personal recognition works only within the object types the loaded model knows.")
                    .font(.footnote)
            } header: { Text("New or selected item") }
            .disabled(locked)

            Section {
                if model.savedItems.isEmpty { Text("No personal items saved yet.") }
                ForEach(model.savedItems) { item in
                    let selected = model.personalName == item.name
                    Button { model.selectItem(item) } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(item.name).font(.title3)
                                Text("\(item.category) · \(item.views) saved \(item.views == 1 ? "view" : "views") · \(item.negatives) \(item.negatives == 1 ? "lookalike" : "lookalikes")")
                                    .font(.subheadline)
                                if item.views == 0 {
                                    Text("Needs saved views with the current model").font(.subheadline)
                                }
                            }
                            Spacer()
                            if selected { Image(systemName: "checkmark").font(.title3.bold()).accessibilityHidden(true) }
                        }
                    }
                    .foregroundStyle(.primary)
                    .accessibilityElement(children: .combine)
                    .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
                    .accessibilityHint("Double-tap to find this item.")
                }
                Button("Find any object of a type instead") { model.chooseCategory(model.target) }
                    .disabled(model.personalName.isEmpty)
            } header: { Text("Saved personal items") }
            .disabled(locked)

            Section {
                Button("Clear personal items", role: .destructive) { confirmClear = true }
                Text("Removes saved views, lookalikes and personal location history. Maps and object types stay.")
                    .font(.footnote)
            }
            .disabled(locked || model.savingRoom || model.clearingCache || !model.backendReady)
        }
        .navigationTitle("Personal items")
        .confirmationDialog("Delete all personal items and their location history?", isPresented: $confirmClear,
                            titleVisibility: .visible) {
            Button("Clear personal items", role: .destructive) { model.clearMemory(personal: true) }
        }
    }
}

struct PlacesScreen: View {
    @ObservedObject var model: NavigatorModel
    @State private var confirmClear = false
    private var locked: Bool { model.running || model.starting }

    var body: some View {
        Form {
            Section {
                Picker("Environment", selection: $model.selectedRoomID) {
                    Text("New environment").tag("")
                    ForEach(model.rooms) { room in Text(room.name).tag(room.id) }
                }
                .disabled(locked)
                if model.selectedRoomID.isEmpty {
                    TextField("Environment name, for example Home", text: $model.roomName)
                        .disabled(locked)
                        .accessibilityLabel("New environment name")
                }
                Text(model.memoryStatus)
                Button(model.savingRoom ? "Saving map…" : "Save environment map now") { model.saveRoom() }
                    .disabled(!model.running || model.demoMode || model.savingRoom)
                Button("Start a separate environment map") { model.newRoom() }
                Text("A map lets the app remember where things were in your home. It saves automatically while you search and restores when you start again. If alignment stalls for 12 seconds, fresh tracking restarts so collision warnings can resume. Saved locations remain stored but need alignment before directions work.")
                    .font(.footnote)
            } header: { Text("Saved environment map") }

            Section {
                if model.savedLocations.isEmpty {
                    Text("Nothing remembered yet. Personal-item locations are saved when your enrolled item is recognized with reliable tracking and depth.")
                }
                ForEach(model.savedLocations) { location in
                    Button { model.findRemembered(location) } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(ObjectNames.displayName(location.label)) · \(model.roomLabel(location.room))").font(.title3)
                            Text("Last seen \(location.seen.formatted(.relative(presentation: .named)))")
                                .font(.subheadline)
                        }
                    }
                    .foregroundStyle(.primary)
                    .accessibilityElement(children: .combine)
                    .accessibilityHint("Double-tap to find it. Then press Start finding.")
                    .disabled(locked || !model.rooms.contains(where: { $0.id == location.room }))
                }
                Text("Only your personalized items have saved object locations, newest first. General object types are searched live. A location is an estimate; things move.")
                    .font(.footnote)
            } header: { Text("Remembered objects") }

            Section {
                Text(model.doorStatus)
                Text(model.distanceUnit.apply(to: model.routeStatus)).font(.subheadline)
                Text("Personal items use remembered locations with doorway detours when needed. General objects use a camera sweep from your current position, then a measured doorway. You do not need to approach walls.")
                    .font(.footnote)
            } header: { Text("Search and navigation") }

            Section {
                Button("Clear spatial memory", role: .destructive) { confirmClear = true }
                Text("Removes saved maps, walls, doors and all object locations. Personal items stay.")
                    .font(.footnote)
            }
            .disabled(locked || model.savingRoom || model.clearingCache || !model.backendReady)
        }
        .navigationTitle("Places and memory")
        .confirmationDialog("Delete all saved maps, walls, doors and object locations?", isPresented: $confirmClear,
                            titleVisibility: .visible) {
            Button("Clear spatial memory", role: .destructive) { model.clearMemory(personal: false) }
        }
    }
}

struct FeedbackScreen: View {
    @ObservedObject var model: NavigatorModel

    var body: some View {
        Form {
            Section {
                Toggle("Spoken guidance", isOn: $model.speechEnabled)
                Toggle("Announce new objects", isOn: $model.autoDescribe)
                Text("In Describe mode, each object is said once when it appears, and again only if it moves to another side or gets clearly closer. Turn this off to hear only hazards, and everything in view when you press Describe now.")
                    .font(.footnote)
                Picker("Speaking speed", selection: $model.speechSpeed) {
                    ForEach(SpeechSpeed.allCases) { speed in Text(speed.title).tag(speed) }
                }
                Picker("Distances in", selection: $model.distanceUnit) {
                    ForEach(DistanceUnit.allCases) { unit in Text(unit.title).tag(unit) }
                }
                Button("Test voice") { model.testVoice() }
                    .disabled(!model.speechEnabled)
                Text("With VoiceOver on, guidance is read by VoiceOver in your VoiceOver voice and speed.")
                    .font(.footnote)
            } header: { Text("Speech") }

            Section {
                Toggle("Proximity cues", isOn: $model.proximityEnabled)
                Text("Find mode uses beeps, including when the selected object leaves view. Beeps speed up as you approach its measured position. Repeat guidance remains available on request.")
                    .font(.footnote)
                if model.supportsHaptics {
                    Toggle("Vibration", isOn: $model.hapticsEnabled)
                } else {
                    Text("This device cannot vibrate. Use sound cues or spoken guidance instead.")
                }
                Toggle("Sound cues", isOn: $model.soundCuesEnabled)
                Text("Left: one low beep. Right: two mid-pitch beeps. Ahead: one high beep. Two falling tones: turn around. Three rising tones: target area reached. A slow low beep means search; two low beeps mean blocked. Three falling tones mean tracking lost. A rough triple buzz means wall or collision: stop.")
                    .font(.footnote)
                Button("Test cues") { model.testFeedbackCue() }
                    .disabled(!model.soundCuesEnabled && (!model.supportsHaptics || !model.hapticsEnabled))
            } header: { Text("Cues") }
        }
        .navigationTitle("Speech, sound and vibration")
    }
}

struct VoiceCommandsScreen: View {
    private let phrases = [
        "What's in front of me in Blind Navigator?",
        "Find my keys with Blind Navigator",
        "What does Blind Navigator see?",
        "Start Blind Navigator",
        "Stop Blind Navigator"
    ]

    var body: some View {
        Form {
            Section {
                ForEach(phrases, id: \.self) { phrase in Text("“Hey Siri, \(phrase)”") }
                Text("“What's in front of me” starts describing; no object needed. “Find” works with any object type or a saved personal item. “Start” uses the mode you used last.")
                    .font(.footnote)
            } header: { Text("Say to Siri") }

            Section {
                Text("Action button (iPhone 15 Pro and later): open Settings, then Action Button, choose Shortcut, and pick Blind Navigator's Describe Surroundings.")
                Text("Back Tap: in the Shortcuts app, make a shortcut with Blind Navigator's Describe Surroundings action. Then open Settings, Accessibility, Touch, Back Tap, and choose that shortcut.")
                ShortcutsLink()
                    .accessibilityHint("Opens the Shortcuts app at Blind Navigator's actions.")
            } header: { Text("Start with one press") }

            Section {
                Text("Two-finger double-tap (Magic Tap) starts or stops finding from anywhere on the main screen.")
                Text("Finding keeps going while Siri or Control Center is briefly open, unless the system interrupts the camera. Leaving the app stops the camera.")
            } header: { Text("VoiceOver") }
        }
        .navigationTitle("Siri and shortcuts")
    }
}

struct DetailsScreen: View {
    @ObservedObject var model: NavigatorModel
    private var locked: Bool { model.running || model.starting }

    var body: some View {
        Form {
            Section {
                Text("Team prototype — use for supervised demos only.")
                Toggle("Demo mode (simulated results)", isOn: $model.demoMode)
                    .disabled(locked)
                Text(model.demoMode ? "Camera stays off. Results are scripted." : "Everything runs on this device. Hold the device upright in portrait orientation.")
                    .font(.footnote)
            } header: { Text("Mode") }

            Section {
                Text(model.backendReady ? "Models ready · \(model.supportedClasses.count) object types" : "Models loading or unavailable")
                Button("Test real model on sample photo") { model.testSamplePhoto() }
                    .disabled(!model.backendReady || locked)
                Toggle("Show camera preview", isOn: $model.showCameraPreview)
            } header: { Text("On-device processing") }

            Section {
                Text(model.tracking)
                Text(model.diagnostics).font(.system(.footnote, design: .monospaced))
            } header: { Text("Session details") }
        }
        .navigationTitle("Testing and details")
    }
}
