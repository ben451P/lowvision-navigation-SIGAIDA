import SwiftUI
import ARKit

@main
struct BlindNavigatorApp: App {
    var body: some Scene { WindowGroup { NavigatorView() } }
}

struct NavigatorView: View {
    @StateObject private var model = NavigatorModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text("Team prototype — use for supervised demos only.")
                    Toggle("Demo mode (simulated results)", isOn: $model.demoMode)
                        .disabled(model.running || model.starting)
                    Text(model.demoMode ? "Camera stays off. Results are scripted." : "Everything runs on this device. Hold the iPad upright in portrait orientation.")
                        .font(.callout)
                }
                Section("On-device processing") {
                    Text(model.backendReady ? "Models ready · \(model.supportedClasses.count) object categories" : "Models loading or unavailable")
                    Text("Personal recognition works within the loaded detector categories. Items absent from the category picker require an expanded detector model.").font(.caption)
                    Button("Test real model on sample photo") { model.testSamplePhoto() }
                        .frame(minHeight: 44).disabled(!model.backendReady)
                    TextField("Personal item name (optional)", text: $model.personalName)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Text("To save a personal item, enter its name, choose its category, start finding, then save 3–5 different views.")
                        .font(.callout)
                }.disabled(model.running || model.starting)
                Section("Saved personal items") {
                    if model.savedItems.isEmpty { Text("No personal items enrolled yet.") }
                    ForEach(model.savedItems) { item in
                        Button { model.selectItem(item) } label: {
                            VStack(alignment: .leading) {
                                Text(item.name + (model.personalName == item.name ? " · selected" : ""))
                                Text("\(item.category) · \(item.views) saved views · \(item.negatives) lookalikes").font(.caption)
                                if item.views == 0 { Text("Needs enrollment with the current model").font(.caption) }
                            }
                        }.disabled(model.running || model.starting)
                    }
                    Button("Find a category instead") { model.personalName = "" }
                        .disabled(model.running || model.starting)
                }
                Section("Room memory") {
                    Picker("Room", selection: $model.selectedRoomID) {
                        Text("New room").tag("")
                        ForEach(model.rooms) { room in Text(room.name).tag(room.id) }
                    }.disabled(model.running || model.starting)
                    if model.selectedRoomID.isEmpty {
                        TextField("Room name, e.g. Bedroom", text: $model.roomName)
                            .disabled(model.running || model.starting)
                    }
                    Text(model.memoryStatus).font(.callout)
                    Button(model.savingRoom ? "Saving room…" : "Save room map") { model.saveRoom() }
                        .disabled(!model.running || model.demoMode || model.savingRoom)
                    Button("Start a separate room map") { model.newRoom() }
                    Text("Saved rooms restore after scanning familiar surroundings. If restoration stalls, stop or start a separate map. Maps save automatically while mapping a named room.").font(.caption)
                }
                Section("Connected rooms in this map") {
                    TextField("Room name / route destination", text: $model.placeName)
                    Button("Mark this room's position") { model.markRoom() }
                        .disabled(!model.running || model.demoMode || model.recordingConnection)
                    Button(model.recordingConnection ? "Finish connection in destination room" : "Record connection from this room") {
                        if model.recordingConnection { model.finishConnection() } else { model.beginConnection() }
                    }.disabled(!model.running || model.demoMode)
                    if model.recordingConnection {
                        Button("Mark doorway or opening here") { model.markDoorway() }
                    }
                    Text(model.doorStatus)
                    Text(model.routeStatus).font(.callout)
                    ForEach(model.house.places) { place in Text(place.name) }
                    ForEach(Array(model.house.connections.enumerated()), id: \.offset) { _, edge in
                        Text("\(model.house.places.first(where: { $0.id == edge.from })?.name ?? "Room") ↔ \(model.house.places.first(where: { $0.id == edge.to })?.name ?? "Room"): \(String(format: "%.1f", edge.length)) m along route")
                    }
                    Text("Use one saved map for your house. Mark the starting room, record a walked path, mark each doorway while standing at its opening, and finish in the next room. Separate old maps cannot be aligned automatically. Save the expanded map before stopping.").font(.caption)
                }
                Section("Remembered locations") {
                    if model.savedLocations.isEmpty { Text("Find an item with depth available to remember its location.") }
                    ForEach(model.savedLocations) { location in
                        Button { model.findRemembered(location) } label: {
                            VStack(alignment: .leading) {
                                Text(location.label + " · " + model.roomLabel(location.room))
                                Text("Last seen \(location.seen.formatted(date: .abbreviated, time: .shortened))").font(.caption)
                            }
                        }.disabled(model.running || model.starting || !model.rooms.contains(where: { $0.id == location.room }))
                    }
                    Text("Newest sightings are listed first: start searching there. Locations are estimates, not proof an item is still there. General categories remember one candidate per room; personal items identify your specific belongings.").font(.caption)
                }
                Section("Find an object") {
                    Picker("Object category", selection: $model.target) {
                        ForEach(model.supportedClasses.isEmpty ? ["person"] : model.supportedClasses, id: \.self) { name in
                            Text(name).tag(name)
                        }
                    }.disabled(model.running || model.starting)
                    Button(model.running || model.starting ? "Stop" : "Start finding") {
                        if model.running || model.starting { model.stop() } else { model.start() }
                    }
                    .font(.title2.bold())
                    .frame(minHeight: 48)
                    .accessibilityHint(model.running ? "Stops capture and feedback" : "Starts the selected mode")
                    if model.needsSettings {
                        Button("Open Settings") {
                            if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                        }
                    }
                }
                Section("Guidance") {
                    Text(model.message).font(.title3).accessibilityIdentifier("guidance")
                    Button("Repeat guidance") { model.repeatGuidance() }.frame(minHeight: 44)
                    if model.demoMode && model.running {
                        Button("Next demo step") { model.nextDemoStep() }.frame(minHeight: 44)
                    }
                }
                Section("Feedback") {
                    Toggle("Spoken guidance", isOn: $model.speechEnabled)
                    if model.supportsHaptics {
                        Toggle("Vibration", isOn: $model.hapticsEnabled)
                    } else {
                        Text("This iPad does not support vibration. Use sound cues or spoken guidance instead.")
                            .font(.callout)
                    }
                    Toggle("Sound cues", isOn: $model.soundCuesEnabled)
                    Button("Test feedback cue") { model.testFeedbackCue() }
                        .disabled(!model.soundCuesEnabled && (!model.supportsHaptics || !model.hapticsEnabled))
                    Text("One short cue signals a target; three signal a hazard. Routine speech finishes before updating. Repeat guidance reads the full message.")
                        .font(.callout)
                }
                if !model.demoMode && model.running {
                    if !model.personalName.isEmpty {
                        Button("Save enrollment view") { model.enrollView() }.frame(minHeight: 44)
                        Button("Save lookalike (not mine)") { model.enrollView(negative: true) }.frame(minHeight: 44)
                    }
                    Section("Camera preview") {
                        CameraPreview(session: model.session)
                            .frame(height: 200)
                            .accessibilityHidden(true)
                    }
                }
                Section("Session details") {
                    Text(model.tracking)
                    Text(model.diagnostics).font(.system(.caption, design: .monospaced))
                }
            }
            .navigationTitle("Blind Navigator")
            .onChange(of: scenePhase) { _, phase in
                if (phase != .active && model.running) || (phase == .background && model.starting) {
                    model.stop(reason: "Session paused. Start again to resume.")
                }
            }
        }
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = false
        return view
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
