import SwiftUI

/// Shown at the top of the main view whenever Neural Engine models have not yet been compiled
/// for the current macOS build, mirroring `PermissionBanner`.
struct NeuralModelBanner: View {
    @ObservedObject var precompiler: NeuralModelPrecompiler
    let isSessionActive: Bool
    let onError: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Neural Engine Models Required")
                .font(.title3).bold()
            Divider()
            Text("Compile Neural Engine interpolation models once for this macOS version before scaling. Compiled models stay cached across app restarts.")
                .font(.callout)
                .foregroundStyle(.secondary)
            CompileModelsButton(precompiler: precompiler, isSessionActive: isSessionActive,
                                prominent: true, onError: onError)
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.windowBackgroundColor))
        .cornerRadius(10)
    }
}

/// Full-width button with an embedded progress bar and live percentage label directly on the button.
struct CompileModelsButton: View {
    @ObservedObject var precompiler: NeuralModelPrecompiler
    let isSessionActive: Bool
    var prominent: Bool = false
    let onError: (String) -> Void

    private var isDisabled: Bool {
        !precompiler.isSupported || precompiler.isCompiling || isSessionActive
    }

    private var label: String {
        if precompiler.isCompiling {
            return String(localized: "Compiling Models… \(precompiler.percent)%")
        }
        if precompiler.isReady {
            return String(localized: "Recompile Neural Models")
        }
        return String(localized: "Compile Neural Models")
    }

    private var fillFraction: CGFloat {
        guard precompiler.isCompiling else { return 0 }
        return CGFloat(min(max(precompiler.progress, 0), 1))
    }

    var body: some View {
        Button {
            precompiler.compile(onError: onError)
        } label: {
            ZStack {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(backgroundColor)
                GeometryReader { proxy in
                    if precompiler.isCompiling {
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(Color.accentColor.opacity(0.85))
                            .frame(width: max(0, proxy.size.width * fillFraction))
                            .animation(.easeInOut(duration: 0.2), value: precompiler.progress)
                    }
                }
                HStack(spacing: 6) {
                    if precompiler.isCompiling {
                        ProgressView()
                            .controlSize(.small)
                            .scaleEffect(0.75)
                    }
                    Text(label)
                        .font(.system(.body, weight: prominent || precompiler.isCompiling ? .medium : .regular))
                        .monospacedDigit()
                        .foregroundStyle(foregroundColor)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
            }
            .frame(maxWidth: .infinity, minHeight: 30)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        }
        .buttonStyle(.plain)
        .disabled(isDisabled)
        .opacity(isSessionActive && !precompiler.isCompiling ? 0.5 : 1.0)
    }

    private var backgroundColor: Color {
        if precompiler.isCompiling {
            return Color.accentColor.opacity(0.22)
        }
        if prominent || !precompiler.isReady {
            return Color.accentColor
        }
        return Color(NSColor.controlColor)
    }

    private var foregroundColor: Color {
        if precompiler.isCompiling || prominent || !precompiler.isReady {
            return .white
        }
        return .primary
    }

    private var borderColor: Color {
        if precompiler.isCompiling || prominent || !precompiler.isReady {
            return Color.accentColor.opacity(0.6)
        }
        return Color(NSColor.separatorColor)
    }
}
