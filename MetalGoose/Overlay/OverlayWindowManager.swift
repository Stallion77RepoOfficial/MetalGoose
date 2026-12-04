import AppKit
import CoreGraphics
import QuartzCore

/// A window that never takes focus: it exists to be looked at, and the app underneath it keeps
/// receiving the keyboard.
final class NonActivatingWindow: NSWindow {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

/// The borderless window that sits over the captured window and shows the engine's output.
@MainActor
final class OverlayWindowManager {

    struct Configuration {
        let screen: NSScreen
        /// The target window's frame in CoreGraphics coordinates.
        let windowFrame: CGRect
        /// Maps input positions from the displayed image to the target window.
        let alignsPointer: Bool
        /// Requested magnification. 1.0 overlays the target window exactly; larger values grow around
        /// the window centre and stop at the screen edges.
        let outputScale: CGFloat
        /// Ignores `outputScale` and covers the whole display.
        let fillsScreen: Bool
        let prefersHDR: Bool
    }

    /// Whether the overlay should currently be drawing. It follows the captured app: while the user is
    /// somewhere else the overlay would be a still image of the game sitting on top of whatever they
    /// switched to, which reads as the game refusing to give up focus.
    var onPresentingChange: ((Bool) -> Void)?
    /// The overlay's size or position changed, so what it holds has to be drawn again.
    var onGeometryChange: (() -> Void)?
    /// The captured window moved, changed size or moved to a screen of a different density, or the app put windows of its
    /// own in front of it or took them away (`windowsAboveTarget`), so the stream has to be asked for it again.
    var onTargetChanged: ((CaptureTarget, _ coveredByAppWindows: Bool) -> Void)?
    var onDisplayChanged: ((NSScreen, DisplayRate, _ hdr: Bool) -> Void)?
    var onTargetWindowChanged: ((CGWindowID) -> Void)?

    private struct FollowRequest: Equatable {
        let target: CaptureTarget
        let covered: Bool
    }

    private var window: NonActivatingWindow?
    private var view: OverlayView?
    private var targetWindowID: CGWindowID = 0
    private var targetPID: pid_t = 0
    private var targetFrame: CGRect = .zero
    private var targetBackingScale: CGFloat = 1
    /// Tracks requested vs confirmed target-follow state sent to `WindowCaptureManager`.
    private var followTracker = FollowTracker<FollowRequest>()
    private var followsTopWindow = true
    private var pendingTopWindowID: CGWindowID = 0
    private var pendingTopWindowHits = 0
    private static let topWindowConfirmHits = 2
    private var targetDisplayID: CGDirectDisplayID?
    private var targetDisplayRate: DisplayRate?
    private var targetColorSpaceName: String?
    private var targetIsFrontmost = true
    private var isPresenting = false

    private var alignsPointer = true
    private var outputScale: CGFloat = 1
    private var fillsScreen = false
    private var prefersHDR = false
    private var activeHDR = false

    private var activationObserver: NSObjectProtocol?
    private var screenObserver: NSObjectProtocol?
    private var pollTimer: Timer?
    private var screenParametersDirty = false

    /// How often the captured window is looked at again via one consolidated WindowServer snapshot.
    private static let pollInterval: TimeInterval = 0.15

    // MARK: - Geometry

    /// Scales the target window by `outputScale`, keeps the aspect ratio, caps the result at the
    /// screen, and keeps it centred on the window.
    private func outputFrame(forWindow cgFrame: CGRect, on screen: NSScreen) -> CGRect {
        if fillsScreen { return screen.frame }

        let windowCocoa = ScreenGeometry.cocoaFrame(from: cgFrame)
        let bounds = screen.frame

        var width = cgFrame.width * outputScale
        var height = cgFrame.height * outputScale
        if width > 0, height > 0 {
            let fit = min(1.0, min(bounds.width / width, bounds.height / height))
            width = (width * fit).rounded()
            height = (height * fit).rounded()
        }

        let x = min(max((windowCocoa.midX - width / 2).rounded(), bounds.minX), bounds.maxX - width)
        let y = min(max((windowCocoa.midY - height / 2).rounded(), bounds.minY), bounds.maxY - height)
        return CGRect(x: x, y: y, width: width, height: height)
    }

    /// Applied on the next refresh, so the overlay tracks a live change of Scale Factor without tearing
    /// the capture down.
    func setOutputScale(_ scale: CGFloat, fillsScreen: Bool) {
        outputScale = max(1.0, scale)
        self.fillsScreen = fillsScreen
        if window != nil { refresh() }
    }

    func setAlignsPointer(_ enabled: Bool) {
        guard alignsPointer != enabled else { return }
        alignsPointer = enabled
        if enabled { refresh() } else { PointerAlignment.shared.stop() }
    }

    /// Draws at the content's resolution where the app magnified its content to the window's pixels (`OverlayView`).
    func setContentMagnification(_ magnification: ContentResolution.Magnification?) {
        guard let view, view.contentMagnification != magnification else { return }
        view.contentMagnification = magnification
        onGeometryChange?()
    }

    /// Pixels a point the overlay is drawn at.
    var drawableScale: CGFloat? { view?.drawableScale }

    /// A running capture is suspended on purpose when its owning app loses focus. The hub
    /// gets that state, so an active session does not look stalled.
    var presentationState: (presenting: Bool, frontmostPID: Int32?, onScreen: Bool?, reason: String?) {
        let frontmost = NSWorkspace.shared.frontmostApplication?.processIdentifier
        guard targetPID != 0 else { return (false, frontmost, nil, nil) }
        let onScreen = isOnScreen()
        let reason: String? = !targetIsFrontmost ? "target-not-frontmost" : !onScreen ? "target-not-onscreen" : nil
        return (isPresenting, frontmost, onScreen, reason)
    }

    // MARK: - Lifecycle

    /// Creates the window and returns the layer the engine should present into.
    func createOverlay(_ configuration: Configuration) -> CAMetalLayer {
        destroyOverlay()

        alignsPointer = configuration.alignsPointer
        outputScale = max(1.0, configuration.outputScale)
        fillsScreen = configuration.fillsScreen
        prefersHDR = configuration.prefersHDR
        activeHDR = configuration.prefersHDR && ScreenGeometry.supportsHDR(of: configuration.screen)
        targetFrame = configuration.windowFrame
        targetBackingScale = configuration.screen.backingScaleFactor
        targetDisplayID = ScreenGeometry.displayID(of: configuration.screen)
        targetDisplayRate = ScreenGeometry.displayRate(of: configuration.screen)
        targetColorSpaceName = ScreenGeometry.captureColorSpaceName(of: configuration.screen, hdr: activeHDR)

        let frame = outputFrame(forWindow: configuration.windowFrame, on: configuration.screen)
        // `frame` is in global coordinates. Given a screen, the window would take it as relative to that screen's origin
        // and open off to the side on any screen but the primary one, until the first refresh moved it.
        let window = NonActivatingWindow(contentRect: frame, styleMask: [.borderless], backing: .buffered,
                                         defer: false, screen: nil)
        window.isReleasedWhenClosed = false
        window.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.maximumWindow)) + 1)
        // Opaque, black until the first image. Measured with the engine: a window that was not opaque, opened just after an
        // opaque window covering the display had closed, got 19 display-link callbacks and then none, and showed nothing;
        // an opaque one never stalled, at the same latency and pacing.
        window.isOpaque = true
        window.backgroundColor = .black
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.acceptsMouseMovedEvents = false
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]

        let view = OverlayView(frame: CGRect(origin: .zero, size: frame.size))
        view.metalLayer.pixelFormat = GPUContext.pixelFormat(hdr: activeHDR)
        view.metalLayer.wantsExtendedDynamicRangeContent = activeHDR
        view.metalLayer.colorspace = ScreenGeometry.metalColorSpace(of: configuration.screen, hdr: activeHDR)
        window.contentView = view
        window.orderFrontRegardless()

        self.window = window
        self.view = view
        isPresenting = true
        screenParametersDirty = false

        screenObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.screenParametersDirty = true
                self.refresh()
            }
        }

        return view.metalLayer
    }

    func destroyOverlay() {
        if let observer = activationObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(observer)
            activationObserver = nil
        }
        if let observer = screenObserver {
            NotificationCenter.default.removeObserver(observer)
            screenObserver = nil
        }
        pollTimer?.invalidate()
        pollTimer = nil
        PointerAlignment.shared.stop()
        window?.orderOut(nil)
        window = nil
        view = nil
        targetWindowID = 0
        targetPID = 0
        followsTopWindow = true
        pendingTopWindowID = 0
        pendingTopWindowHits = 0
        prefersHDR = false
        activeHDR = false
        followTracker.reset()
        targetDisplayID = nil
        targetDisplayRate = nil
        targetColorSpaceName = nil
    }

    /// Starts following the captured window and the app that owns it.
    func setTarget(windowID: CGWindowID, pid: pid_t, followsTopWindow: Bool = true) {
        targetWindowID = windowID
        targetPID = pid
        self.followsTopWindow = followsTopWindow
        pendingTopWindowID = 0
        pendingTopWindowHits = 0
        // What the stream was started with: the window alone, where the overlay was created.
        let initialScreen = ScreenGeometry.screen(containing: targetFrame)
        let initialTarget = CaptureTarget(windowID: windowID, frame: targetFrame, backingScale: targetBackingScale,
                                          ownerPID: pid,
                                          colorSpaceName: initialScreen.map { ScreenGeometry.captureColorSpaceName(of: $0, hdr: activeHDR) },
                                          hdr: activeHDR)
        followTracker.seed(FollowRequest(target: initialTarget, covered: false))
        // Seeded from the world rather than assumed, so the overlay does not show itself over an app
        // the user never left MetalGoose for. The observer only fires on a change, and starting a
        // capture from MetalGoose's own window means the first change is the one that brings the
        // target forward.
        targetIsFrontmost = NSWorkspace.shared.frontmostApplication?.processIdentifier == pid

        if let observer = activationObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(observer)
        }
        activationObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
        ) { [weak self] notification in
            let app = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            let pid = app?.processIdentifier
            MainActor.assumeIsolated {
                guard let self, self.targetPID != 0 else { return }
                self.targetIsFrontmost = pid == self.targetPID
                if self.targetIsFrontmost { self.refresh() } else { self.applyPresenting(false) }
            }
        }

        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: Self.pollInterval, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refresh() }
        }
        refresh()
    }

    func didFinishFollow(target: CaptureTarget, covered: Bool, succeeded: Bool) {
        guard targetPID != 0 else { return }
        followTracker.complete(FollowRequest(target: target, covered: covered), succeeded: succeeded, now: CACurrentMediaTime())
    }

    // MARK: - Following the target

    private func windowInfo() -> [String: Any]? {
        guard targetWindowID != 0,
              let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], targetWindowID) as? [[String: Any]] else { return nil }
        return list.first {
            ($0[kCGWindowNumber as String] as? UInt32) == targetWindowID
                && ($0[kCGWindowOwnerPID as String] as? Int32) == targetPID
        }
    }

    private func isOnScreen() -> Bool {
        (windowInfo()?[kCGWindowIsOnscreen as String] as? Bool) == true
    }

    /// WindowServer lists these front to back. Higher-level windows need application capture, and same-level
    /// children such as sheets already appear in single-window capture. Both can receive a mapped click.
    private func windowsAboveTarget(_ frame: CGRect, layer: Int, includeInputWindows: Bool,
                                    in onScreenList: [[String: Any]]) -> (windows: [TargetWindow], covered: Bool) {
        var windows: [TargetWindow] = []
        var covered = false
        for info in onScreenList {
            if (info[kCGWindowNumber as String] as? CGWindowID) == targetWindowID { break }
            let higher = ((info[kCGWindowLayer as String] as? Int) ?? 0) > layer
            guard (info[kCGWindowOwnerPID as String] as? Int32) == targetPID,
                  includeInputWindows || higher,
                  ((info[kCGWindowAlpha as String] as? Double) ?? 1) > 0.01,
                  let bounds = info[kCGWindowBounds as String] as? [String: CGFloat],
                  let x = bounds["X"], let y = bounds["Y"], let w = bounds["Width"], let h = bounds["Height"] else { continue }
            let rect = CGRect(x: x, y: y, width: w, height: h)
            let overlap = frame.intersection(rect)
            guard !overlap.isNull, overlap.width >= 1, overlap.height >= 1 else { continue }
            if !includeInputWindows { return ([], true) }
            if let id = info[kCGWindowNumber as String] as? CGWindowID { windows.append(TargetWindow(id: id, frame: rect)) }
            if higher { covered = true }
        }
        return (windows, covered)
    }

    private func applyPresenting(_ presenting: Bool) {
        guard presenting != isPresenting else { return }
        isPresenting = presenting
        if presenting {
            window?.orderFrontRegardless()
        } else {
            window?.orderOut(nil)
        }
        if !presenting { PointerAlignment.shared.stop() }
        onPresentingChange?(presenting)
    }

    private func findTargetInfo(id: CGWindowID, in list: [[String: Any]]) -> [String: Any]? {
        list.first {
            ($0[kCGWindowNumber as String] as? UInt32) == id
                && ($0[kCGWindowOwnerPID as String] as? Int32) == targetPID
        }
    }

    /// Re-reads the captured window and brings the overlay into line with it using a single
    /// consolidated WindowServer query (skipped completely while the target app is not frontmost).
    func refresh() {
        guard let window, let view, targetPID != 0 else { return }
        guard targetIsFrontmost else {
            applyPresenting(false)
            return
        }

        let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
        guard let onScreenList = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]] else {
            applyPresenting(false)
            return
        }

        var info = findTargetInfo(id: targetWindowID, in: onScreenList)
        let currentOnScreen = info != nil

        // Follow when a multi-window target (e.g. game launcher -> game window) opens or promotes
        // a new ordinary layer-0 main window while active.
        if followsTopWindow,
           let top = TargetWindowFinder.topWindow(ofProcess: targetPID, in: onScreenList),
           top.id != targetWindowID {
            let immediate = !currentOnScreen
            if immediate {
                targetWindowID = top.id
                pendingTopWindowID = 0
                pendingTopWindowHits = 0
                onTargetWindowChanged?(top.id)
                info = findTargetInfo(id: targetWindowID, in: onScreenList)
            } else {
                if pendingTopWindowID == top.id {
                    pendingTopWindowHits += 1
                } else {
                    pendingTopWindowID = top.id
                    pendingTopWindowHits = 1
                }
                if pendingTopWindowHits >= Self.topWindowConfirmHits {
                    targetWindowID = top.id
                    pendingTopWindowID = 0
                    pendingTopWindowHits = 0
                    onTargetWindowChanged?(top.id)
                    info = findTargetInfo(id: targetWindowID, in: onScreenList)
                }
            }
        } else {
            pendingTopWindowID = 0
            pendingTopWindowHits = 0
        }

        guard let info,
              let bounds = info[kCGWindowBounds as String] as? [String: CGFloat],
              let x = bounds["X"], let y = bounds["Y"], let width = bounds["Width"], let height = bounds["Height"] else {
            applyPresenting(false)
            return
        }

        // The snapshot only contains on-screen windows and `targetIsFrontmost` was checked above.
        let onScreen = (info[kCGWindowIsOnscreen as String] as? Bool) ?? true
        applyPresenting(onScreen)
        guard isPresenting else { return }

        let cgFrame = CGRect(x: x, y: y, width: width, height: height)
        guard let screen = ScreenGeometry.screen(containing: cgFrame) else { PointerAlignment.shared.stop(); return }
        let frame = outputFrame(forWindow: cgFrame, on: screen)
        if window.frame != frame {
            window.setFrame(frame, display: false)
            view.frame = CGRect(origin: .zero, size: frame.size)
            onGeometryChange?()
        }

        let effectiveHDR = prefersHDR && ScreenGeometry.supportsHDR(of: screen)
        let colorSpaceName = ScreenGeometry.captureColorSpaceName(of: screen, hdr: effectiveHDR)
        let id = ScreenGeometry.displayID(of: screen)
        if id != targetDisplayID || screenParametersDirty || effectiveHDR != activeHDR || colorSpaceName != targetColorSpaceName {
            if let rate = ScreenGeometry.displayRate(of: screen) {
                screenParametersDirty = false
                if id != targetDisplayID || rate != targetDisplayRate || effectiveHDR != activeHDR || colorSpaceName != targetColorSpaceName {
                    targetDisplayID = id
                    targetDisplayRate = rate
                    activeHDR = effectiveHDR
                    targetColorSpaceName = colorSpaceName
                    onDisplayChanged?(screen, rate, effectiveHDR)
                }
            }
        }

        let target = CaptureTarget(windowID: targetWindowID, frame: cgFrame, backingScale: screen.backingScaleFactor,
                                   ownerPID: targetPID,
                                   colorSpaceName: colorSpaceName,
                                   hdr: effectiveHDR)
        let output = ScreenGeometry.cgFrame(from: frame)
        let mapping = alignsPointer ? PointerMapping(window: cgFrame, output: output) : nil
        let above = windowsAboveTarget(cgFrame, layer: (info[kCGWindowLayer as String] as? Int) ?? 0,
                                       includeInputWindows: mapping != nil, in: onScreenList)
        let request = FollowRequest(target: target, covered: above.covered)
        if followTracker.shouldSend(request, now: CACurrentMediaTime()) {
            onTargetChanged?(target, above.covered)
        }
        targetFrame = cgFrame
        targetBackingScale = screen.backingScaleFactor

        if let mapping {
            PointerAlignment.shared.update(pid: targetPID, main: TargetWindow(id: targetWindowID, frame: cgFrame),
                                           children: above.windows, mapping: mapping, display: ScreenGeometry.cgFrame(from: screen.frame),
                                           screenTop: frame.maxY + output.minY)
        } else {
            PointerAlignment.shared.stop()
        }
    }

    /// The target is the frontmost app but the overlay is not on the active Space: the target went
    /// fullscreen, which gets a Space of its own that the overlay cannot join.
    func isTargetInUnreachableSpace() -> Bool {
        guard let window, targetPID != 0,
              NSWorkspace.shared.frontmostApplication?.processIdentifier == targetPID else { return false }
        return !window.isOnActiveSpace
    }
}
