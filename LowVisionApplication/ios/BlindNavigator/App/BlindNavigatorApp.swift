import SwiftUI
import ARKit

@main
struct BlindNavigatorApp: App {
    var body: some Scene { WindowGroup { NavigatorView() } }
}

struct NavigatorView: View {
    @State private var clearPersonalConfirmation = false
    @State private var clearSpatialConfirmation = false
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
                if !model.demoMode && model.running {
                    Section("Camera and personal enrollment") {
                        CameraPreview(session: model.session)
                            .aspectRatio(model.cameraAspectRatio, contentMode: .fit)
                            .frame(maxWidth: .infinity)
                            .listRowInsets(EdgeInsets())
                            .accessibilityHidden(true)
                        if !model.personalName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            Text("\(model.personalName) · \(model.personalViewCount) saved views")
                            Button(model.enrollNextFrame == 0 ? "Save enrollment view" : "Waiting for a clear view…") { model.enrollView() }
                                .frame(minHeight: 44).disabled(model.enrollNextFrame != 0)
                            Button("Save lookalike (not mine)") { model.enrollView(negative: true) }
                                .frame(minHeight: 44).disabled(model.enrollNextFrame != 0 || model.personalViewCount == 0)
                            if !model.enrollmentMessage.isEmpty { Text(model.enrollmentMessage).font(.callout) }
                        }
                    }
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
                Section("Saved environment map") {
                    Picker("Environment", selection: $model.selectedRoomID) {
                        Text("New environment").tag("")
                        ForEach(model.rooms) { room in Text(room.name).tag(room.id) }
                    }.disabled(model.running || model.starting)
                    if model.selectedRoomID.isEmpty {
                        TextField("Environment name, e.g. Home", text: $model.roomName)
                            .disabled(model.running || model.starting)
                    }
                    Text(model.memoryStatus).font(.callout)
                    Button(model.savingRoom ? "Saving room…" : "Save environment map") { model.saveRoom() }
                        .disabled(!model.running || model.demoMode || model.savingRoom)
                    Button("Start a separate environment map") { model.newRoom() }
                    Text("Saved-map alignment keeps trying while live camera recognition runs. Remembered-location guidance becomes available after alignment succeeds.").font(.caption)
                }
                Section("World-coordinate navigation") {
                    Text(model.doorStatus)
                    Text(model.routeStatus).font(.callout)
                    if model.isPersonalSearch {
                        Text("Personal items: follow their saved positions directly, using known doorways when a wall blocks the path.").font(.caption)
                    } else {
                        Text(model.roomSearchStatus)
                        Text("Category search: slowly look around from where you are. After a sustained camera sweep, try a measured doorway to another area. You do not need to approach walls. Category-object positions are not remembered.").font(.caption)
                    }
                }
                Section("Clear saved memory") {
                    Button("Clear personal items", role: .destructive) { clearPersonalConfirmation = true }
                    Button("Clear spatial memory", role: .destructive) { clearSpatialConfirmation = true }
                    Text("Personal clearing removes enrolled views, lookalikes and personal location history. Spatial clearing removes saved maps, walls, doors and all object locations; enrolled items remain.").font(.caption)
                }.disabled(model.running || model.starting || model.savingRoom || model.clearingCache || !model.backendReady)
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
                    Text("Newest sightings are listed first: start searching there. Locations are estimates, not proof an item is still there. Only personal items have saved object locations; category search uses live detections.").font(.caption)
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
                    if model.running && !model.demoMode, let map = model.targetMapToRestore {
                        Button("Restore target's map: \(map.name)") { model.restoreTargetMap() }
                            .disabled(model.savingRoom || model.clearingCache)
                        Text("Separate saved maps have different coordinate origins. Restoring aligns the target before distance and doorway guidance can begin.").font(.caption)
                    }
                    if model.running && !model.demoMode {
                        if model.waitingForRelocalization {
                            Button("Stop alignment — start a fresh map") { model.recoverLiveFinding() }
                        } else {
                            if model.tracking != "Tracking normal" {
                                Button("Restart live tracking") { model.recoverLiveFinding() }
                            }
                            if model.isPersonalSearch {
                                Button("Not here — try another saved location") { model.tryNextArea() }
                                Button("Retry saved locations") { model.retryNearbyAreas() }
                            } else {
                                Button("Restart current room search") { model.restartRoomSearch() }
                            }
                        }
                    }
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
                Section("Session details") {
                    Text(model.tracking)
                    Text(model.diagnostics).font(.system(.caption, design: .monospaced))
                }
            }
            .navigationTitle("Blind Navigator")
            .confirmationDialog("Delete all personal items and their location history?", isPresented: $clearPersonalConfirmation, titleVisibility: .visible) {
                Button("Clear personal items", role: .destructive) { model.clearMemory(personal: true) }
            }
            .confirmationDialog("Delete all saved maps, walls, doors and object locations?", isPresented: $clearSpatialConfirmation, titleVisibility: .visible) {
                Button("Clear spatial memory", role: .destructive) { model.clearMemory(personal: false) }
            }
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
