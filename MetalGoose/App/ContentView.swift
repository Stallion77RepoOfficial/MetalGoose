import SwiftUI

struct ContentView: View {
    @ObservedObject var settings: CaptureSettings
    @ObservedObject var permissions: PermissionManager
    @ObservedObject var modelPrecompiler: NeuralModelPrecompiler
    @ObservedObject var controller: ScalingController
    @StateObject private var updater = AutoUpdater.shared

    private var versionString: String {
        let info = Bundle.main.infoDictionary
        return "v\(info?["CFBundleShortVersionString"] as? String ?? "") (\(info?["CFBundleVersion"] as? String ?? ""))"
    }

    private var macOSVersionString: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "macOS \(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }

    private var permissionsGranted: Bool { controller.permissionsAllowScaling }
    private var appReady: Bool { controller.canStartScaling }

    var body: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            detail
        }
        .overlay(alignment: .bottomLeading) {
            Text(verbatim: macOSVersionString)
                .font(.caption2)
                .foregroundColor(.gray.opacity(0.5))
                .padding(.leading, 16)
                .padding(.bottom, 12)
        }
        .background(WindowReader { controller.mainWindow = $0 })
        .onAppear { permissions.startMonitoring() }
        .onDisappear { permissions.stopMonitoring() }
        .alert("MetalGoose", isPresented: Binding(
            get: { controller.alertMessage != nil },
            set: { if !$0 { controller.alertMessage = nil } }),
               presenting: controller.alertMessage
        ) { _ in
            Button("OK", role: .cancel) { controller.alertMessage = nil }
        } message: { message in
            Text(verbatim: message)
        }
        .modifier(UpdateAlerts(updater: updater))
    }

    // MARK: - Sidebar

    private var sidebar: some View {
        VStack(alignment: .leading) {
            HStack {
                Image("GooseLogo")
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(width: 40, height: 40)
                    .cornerRadius(8)
                Text("MetalGoose").font(.headline)
            }
            .padding([.top, .horizontal])

            Spacer()

            HStack {
                Spacer()
                Menu {
                    Button("About") { controller.alertMessage = "MetalGoose \(versionString)" }
                    Button("Check for Updates") { updater.checkForUpdates() }
                } label: {
                    Image(systemName: "gearshape")
                }
            }
            .padding()
        }
        .frame(minWidth: 200)
        .disabled(controller.isTransitioning)
        .navigationTitle("MetalGoose")
    }

    // MARK: - Detail

    private var detail: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if !permissionsGranted {
                    PermissionBanner(permissions: permissions)
                        .padding(.bottom, 8)
                }

                if modelPrecompiler.isSupported && !modelPrecompiler.isReady {
                    NeuralModelBanner(precompiler: modelPrecompiler,
                                      isSessionActive: controller.isActive || controller.isTransitioning) { message in
                        controller.alertMessage = message
                    }
                    .padding(.bottom, 8)
                }

                header

                HStack(alignment: .top, spacing: 20) {
                    leftColumn
                        .disabled(!appReady || controller.isTransitioning)
                        .opacity(appReady ? 1.0 : 0.5)
                    rightColumn
                }
            }
            .padding(24)
        }
    }

    private var header: some View {
        HStack {
            Text("MetalGoose").font(.largeTitle).bold()
            Spacer()

            switch controller.phase {
            case .active:
                Button("Stop Scaling", role: .destructive) { controller.stop() }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
            case .countingDown(let remaining):
                Text(verbatim: "\(remaining)").font(.title2.monospacedDigit())
            case .idle:
                Button("Start Scaling") { controller.startCountdown() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(!appReady || controller.isTransitioning)
            }
        }
        .padding(.bottom, 10)
    }

    private var leftColumn: some View {
        VStack(spacing: 16) {
            ConfigPanel(title: "Upscaling") {
                PickerRow(label: "Method", selection: $settings.scalingMethod)
                if settings.isUpscaling {
                    PickerRow(label: "Scale Factor", selection: $settings.scaleFactor)
                    PickerRow(label: "Render Scale", selection: $settings.renderScale)
                }
            }

            ConfigPanel(title: "Frame Generation") {
                PickerRow(label: "Mode", selection: $settings.frameGenMode)

                // A mode with one multiplier has nothing to choose, and a row that reports a figure
                // nothing can change reads as a control that stopped responding.
                if settings.frameGenMode != .off {
                    SliderRow(label: "Multiplier", value: $settings.frameGenMultiplier,
                              values: settings.frameGenMode.multipliers)
                    if settings.hdr && settings.effectiveMultiplier > 2 {
                        Text("4× frame generation requires HDR off.")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                }
            }

            ConfigPanel(title: "Anti-Aliasing") {
                PickerRow(label: "Mode", selection: $settings.aaMode)
            }
        }
    }

    private var rightColumn: some View {
        VStack(spacing: 16) {
            Group {
                if settings.isUpscaling {
                    ConfigPanel(title: "MGUP-1 Settings") {
                        PickerRow(label: "Sharpening", selection: $settings.sharpening)
                    }
                }

                ConfigPanel(title: "Display Settings") {
                    ToggleRow(label: "Show MG HUD", isOn: $settings.showMGHUD)
                    ToggleRow(label: "Align Pointer", isOn: $settings.alignPointer)
                    ToggleRow(label: "VSync", isOn: $settings.vsync)
                    ToggleRow(label: "VRR", isOn: $settings.vrr)
                    ToggleRow(label: "Triple Buffering", isOn: $settings.tripleBuffering)
                        .disabled(controller.isActive)
                    ToggleRow(label: "HDR", isOn: $settings.hdr)
                        .disabled(controller.isActive)
                }
            }
            .disabled(!appReady || controller.isTransitioning)
            .opacity(appReady ? 1.0 : 0.5)

            ConfigPanel(title: "Maintenance") {
                Button {
                    controller.alertMessage = MetalCache.clear()
                } label: {
                    Text("Clear Metal Cache").frame(maxWidth: .infinity)
                }
                .disabled(!appReady || controller.isActive || controller.isTransitioning)
                .opacity(appReady ? 1.0 : 0.5)

                if modelPrecompiler.isSupported {
                    CompileModelsButton(precompiler: modelPrecompiler,
                                        isSessionActive: controller.isActive || controller.isTransitioning) { message in
                        controller.alertMessage = message
                    }
                }
            }
        }
    }
}
