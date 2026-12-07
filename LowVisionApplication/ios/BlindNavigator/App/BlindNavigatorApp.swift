import SwiftUI
import ARKit

@main
struct BlindNavigatorApp: App {
    var body: some Scene { WindowGroup { NavigatorView() } }
}

/// High-contrast fills for the main button: white text on these is above 7:1 contrast.
let startFill = Color(red: 0.0, green: 0.39, blue: 0.0)
let stopFill = Color(red: 0.62, green: 0.0, blue: 0.0)

enum Screen: Hashable {
    case personalItems, places, feedback, voiceCommands, details
}

/// Main screen: guidance, the object to find, and one large Start/Stop button come first,
/// so a VoiceOver user reaches them in three swipes. Everything else is one level down.
struct NavigatorView: View {
    @StateObject private var model = NavigatorModel.shared
    @Environment(\.scenePhase) private var scenePhase
    @State private var choosingObject = false

    private var active: Bool { model.running || model.starting }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    guidanceCard
                    modeChoice
                    if model.mode == .find { objectButton }
                    startStopButton
                    sessionActions
                    if model.running && !model.demoMode && model.showCameraPreview {
                        CameraPreview(session: model.session)
                            .aspectRatio(model.cameraAspectRatio, contentMode: .fit)
                            .frame(maxWidth: .infinity)
                            .clipShape(RoundedRectangle(cornerRadius: 16))
                            .accessibilityHidden(true)
                    }
                    moreSection
                    Text("Team prototype — use for supervised demos only.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                .padding()
            }
            .navigationTitle("Blind Navigator")
            .navigationDestination(for: Screen.self) { screen in
                switch screen {
                case .personalItems: PersonalItemsScreen(model: model)
                case .places: PlacesScreen(model: model)
                case .feedback: FeedbackScreen(model: model)
                case .voiceCommands: VoiceCommandsScreen()
                case .details: DetailsScreen(model: model)
                }
            }
            .sheet(isPresented: $choosingObject) { ObjectPickerView(model: model) }
        }
        // VoiceOver Magic Tap (two-finger double-tap) starts or stops finding from anywhere.
        .accessibilityAction(.magicTap) { model.toggleFinding() }
        .onChange(of: scenePhase) { _, phase in
            // Only leaving the app stops the camera. Siri, Control Center (e.g. the flashlight)
            // and notifications make the app briefly inactive and should not end a search.
            if phase == .background && active {
                model.stop(reason: "Session paused. Start again to resume.")
            }
            if phase == .active { model.sceneBecameActive() }
        }
    }

    private var guidanceCard: some View {
        Button { model.repeatGuidance() } label: {
            VStack(alignment: .leading, spacing: 8) {
                if model.demoMode {
                    Text("Demo mode: results are simulated")
                        .font(.headline)
                        .foregroundStyle(stopFill)
                }
                Text(model.displayMessage)
                    .font(.title2.weight(.semibold))
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                Text(model.statusLine)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
            .background(RoundedRectangle(cornerRadius: 16).fill(Color(.secondarySystemBackground)))
        }
        .buttonStyle(.plain)
        .accessibilityLabel((model.demoMode ? "Demo mode, results are simulated. " : "")
                            + model.displayMessage + " " + model.statusLine)
        .accessibilityHint("Double-tap to hear the guidance again.")
        .accessibilityIdentifier("guidance")
    }

    /// Two large choices instead of a small segmented control.
    private var modeChoice: some View {
        HStack(spacing: 12) {
            modeButton(.describe, title: "Describe", detail: "What's around me", systemImage: "eye")
            modeButton(.find, title: "Find", detail: "One object", systemImage: "scope")
        }
        .disabled(active)
    }

    private func modeButton(_ mode: NavigatorMode, title: String, detail: String, systemImage: String) -> some View {
        let selected = model.mode == mode
        return Button { model.mode = mode } label: {
            VStack(spacing: 4) {
                Image(systemName: systemImage).font(.title2.bold())
                Text(title).font(.title3.bold())
                Text(detail).font(.footnote)
            }
            .multilineTextAlignment(.center)
            .padding(.vertical, 8)
            .foregroundStyle(selected ? Color(.systemBackground) : Color.primary)
            .frame(maxWidth: .infinity, minHeight: 88)
            .background(RoundedRectangle(cornerRadius: 16).fill(selected ? Color.primary : Color(.secondarySystemBackground)))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(Color.primary.opacity(0.6), lineWidth: 2))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(mode == .describe ? "Describe what's around me" : "Find one object")
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
        .accessibilityHint(active ? "Stop first to change mode." : "")
    }

    private var objectButton: some View {
        Button { choosingObject = true } label: {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Object to find")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    Text(model.targetTitle)
                        .font(.title3.bold())
                        .multilineTextAlignment(.leading)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.title3.bold())
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, minHeight: 64, alignment: .leading)
            .padding(.horizontal)
            .background(RoundedRectangle(cornerRadius: 16).strokeBorder(Color.primary.opacity(0.6), lineWidth: 2))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(active)
        .accessibilityLabel("Object to find: \(model.targetTitle)")
        .accessibilityHint(active ? "Stop finding to choose a different object." : "Double-tap to choose a different object.")
        .accessibilityIdentifier("objectToFind")
    }

    private var startStopButton: some View {
        let describing = model.mode == .describe
        let title = active ? "Stop" : describing ? "Start describing" : "Start finding"
        return Button { model.toggleFinding() } label: {
            Label(title, systemImage: active ? "stop.fill" : "play.fill")
                .font(.title.bold())
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity, minHeight: 88)
                .background(RoundedRectangle(cornerRadius: 20).fill(active ? stopFill : startFill))
        }
        .buttonStyle(.plain)
        .disabled(model.clearingCache)
        .accessibilityLabel(active ? "Stop"
                            : describing ? "Start describing what's around me" : "Start finding \(model.targetTitle)")
        .accessibilityHint(active ? "Stops the camera, speech and cues."
                           : "Starts the camera. Hold the device upright and turn slowly. A two-finger double-tap also starts or stops.")
        .accessibilityIdentifier("startStop")
    }

    @ViewBuilder private var sessionActions: some View {
        let finding = model.mode == .find
        VStack(alignment: .leading, spacing: 12) {
            ActionButton(title: finding || !model.running ? "Repeat guidance" : "Describe now",
                         systemImage: "speaker.wave.2.fill") { model.repeatGuidance() }
                .accessibilityHint(finding || !model.running ? "" : "Says everything recognized in view.")
            if model.needsSettings {
                ActionButton(title: "Open Settings to allow the camera", systemImage: "gear") {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
            }
            if model.running && !model.demoMode {
                if model.waitingForRelocalization {
                    ActionButton(title: "Stop alignment and start a fresh map", systemImage: "forward.fill") { model.recoverLiveFinding() }
                } else if model.trackingTrouble {
                    ActionButton(title: "Restart tracking", systemImage: "arrow.clockwise") { model.recoverLiveFinding() }
                }
            }
            if finding && model.running && !model.demoMode {
                if let map = model.targetMapToRestore {
                    ActionButton(title: "Restore saved map: \(map.name)", systemImage: "map") { model.restoreTargetMap() }
                        .disabled(model.savingRoom || model.clearingCache)
                        .accessibilityHint("The object was last seen in that map. Restoring lines up its location before directions can start.")
                }
                if !model.waitingForRelocalization {
                    if model.isPersonalSearch {
                        ActionButton(title: "Not here, try another saved location", systemImage: "arrow.right.circle") { model.tryNextArea() }
                        ActionButton(title: "Retry saved locations", systemImage: "arrow.counterclockwise") { model.retryNearbyAreas() }
                    } else {
                        Text(model.roomSearchStatus).font(.callout)
                        ActionButton(title: "Restart current room search", systemImage: "arrow.counterclockwise") { model.restartRoomSearch() }
                    }
                }
                if !model.personalName.isEmpty {
                    Text("\(model.personalViewCount) saved views").font(.callout)
                    if !model.enrollmentMessage.isEmpty {
                        Text(model.enrollmentMessage).font(.callout).accessibilityIdentifier("enrollmentStatus")
                    }
                    ActionButton(title: model.enrollNextFrame == 0 ? "Save a view of \(model.personalName)" : "Waiting to save a view…", systemImage: "camera") { model.enrollView() }
                        .disabled(model.enrollNextFrame != 0)
                        .accessibilityHint("Saves what the camera sees now as a view of your item. Save 3 to 5 views from different sides.")
                    ActionButton(title: "Save lookalike (not mine)", systemImage: "camera.badge.ellipsis") { model.enrollView(negative: true) }
                        .disabled(model.enrollNextFrame != 0 || model.personalViewCount == 0)
                        .accessibilityHint("Teaches the app that the similar object in view is not your item.")
                }
            }
            if model.demoMode && model.running {
                ActionButton(title: "Next demo step", systemImage: "forward") { model.nextDemoStep() }
            }
        }
    }

    private var moreSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("More")
                .font(.title2.bold())
                .accessibilityAddTraits(.isHeader)
                .padding(.top, 8)
            MenuLink(title: "Personal items", detail: "\(model.savedItems.count) saved",
                     systemImage: "tag", screen: .personalItems)
            MenuLink(title: "Places and memory", detail: "Saved maps and last-seen locations",
                     systemImage: "map", screen: .places)
            MenuLink(title: "Speech, sound and vibration", detail: "Voice speed, units and cues",
                     systemImage: "speaker.wave.2", screen: .feedback)
            MenuLink(title: "Siri and shortcuts", detail: "Voice commands and one-press start",
                     systemImage: "mic", screen: .voiceCommands)
            MenuLink(title: "Testing and details", detail: "Demo mode, sample photo and diagnostics",
                     systemImage: "wrench.and.screwdriver", screen: .details)
        }
    }
}

/// Full-width, large-text secondary action with a high-contrast outline.
struct ActionButton: View {
    let title: String
    let systemImage: String
    var role: ButtonRole?
    let action: () -> Void

    var body: some View {
        Button(role: role, action: action) {
            Label(title, systemImage: systemImage)
                .font(.title3.weight(.semibold))
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
        }
        .buttonStyle(.bordered)
        .tint(role == .destructive ? .red : .primary)
        .controlSize(.large)
    }
}

struct MenuLink: View {
    @ScaledMetric(relativeTo: .title3) private var iconWidth: CGFloat = 32
    let title: String
    let detail: String
    let systemImage: String
    let screen: Screen

    var body: some View {
        NavigationLink(value: screen) {
            HStack(spacing: 12) {
                Image(systemName: systemImage)
                    .font(.title3)
                    .frame(width: iconWidth)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.title3.weight(.semibold))
                    Text(detail).font(.subheadline).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            .multilineTextAlignment(.leading)
            .frame(maxWidth: .infinity, minHeight: 60, alignment: .leading)
            .padding(.horizontal)
            .background(RoundedRectangle(cornerRadius: 14).fill(Color(.secondarySystemBackground)))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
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
