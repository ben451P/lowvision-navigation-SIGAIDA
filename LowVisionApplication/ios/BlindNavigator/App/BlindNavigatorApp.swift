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
                    Text(model.companionReplay ? "Camera stays off. The Mac processes simulated detections and depth." : model.demoMode ? "Camera stays off. Results are scripted." : "Camera frames and depth are sent to your Mac companion on the local network.")
                        .font(.callout)
                }
                Section("Mac companion") {
                    Toggle("Companion replay (camera off)", isOn: $model.companionReplay)
                    TextField("Companion URL", text: $model.companionURL)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("Pairing token from Mac terminal", text: $model.pairingToken)
                    Button("Test real model on sample photo") { model.testSamplePhoto() }
                        .frame(minHeight: 44)
                    Text("The sample check detects a person in a saved photo. It does not use your camera.")
                        .font(.callout)
                    TextField("Personal item name (optional)", text: $model.personalName)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Text("For live use, turn off both demo switches. Keep the phone upright. Use the same trusted Wi-Fi network as the Mac.")
                        .font(.callout)
                }.disabled(model.running || model.starting)
                Section("Find an object") {
                    TextField("Object name", text: $model.target)
                        .accessibilityLabel("Object to find")
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .disabled(model.running || model.starting)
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
                    if model.companionReplay && model.running {
                        Button("Next pipeline replay step") { model.nextCompanionStep() }.frame(minHeight: 44)
                    } else if model.demoMode && model.running {
                        Button("Next demo step") { model.nextDemoStep() }.frame(minHeight: 44)
                    }
                }
                Section("Feedback") {
                    Toggle("Spoken guidance", isOn: $model.speechEnabled)
                    Toggle("Vibration", isOn: $model.hapticsEnabled)
                    Text("Direction is spoken. One pulse signals a target; three pulses signal a hazard. Closer targets use a stronger pulse.")
                        .font(.callout)
                }
                if !model.demoMode && !model.companionReplay && model.running {
                    if !model.personalName.isEmpty {
                        Button("Save enrollment view") { model.enrollView() }.frame(minHeight: 44)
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
