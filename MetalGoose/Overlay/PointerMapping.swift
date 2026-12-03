import CoreGraphics
import Darwin

/// Screen points in the displayed picture and the captured window use the same top-left origin.
struct PointerMapping: Equatable, Sendable {
    let window: CGRect
    let output: CGRect

    init?(window: CGRect, output: CGRect) {
        guard !window.isEmpty, !output.isEmpty, !window.isInfinite, !output.isInfinite,
              window.origin.x.isFinite, window.origin.y.isFinite, output.origin.x.isFinite, output.origin.y.isFinite,
              window.size.width.isFinite, window.size.height.isFinite, output.size.width.isFinite, output.size.height.isFinite,
              abs(window.minX - output.minX) > 0.5 || abs(window.minY - output.minY) > 0.5
                || abs(window.maxX - output.maxX) > 0.5 || abs(window.maxY - output.maxY) > 0.5 else { return nil }
        self.window = window
        self.output = output
    }

    /// May extend outside the image during a drag that began inside it.
    func sourcePoint(at point: CGPoint) -> CGPoint {
        CGPoint(x: window.minX + (point.x - output.minX) / output.width * window.width,
                y: window.minY + (point.y - output.minY) / output.height * window.height)
    }

    /// AppKit reads a window number and a window-local point in addition to Quartz's global point. On macOS 27
    /// CoreGraphics exports the window-local setter, but the SDK names only the global setter.
    private typealias SetWindowLocation = @convention(c) (CGEvent, CGPoint) -> Void
    private static let setWindowLocation: SetWindowLocation? = {
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGEventSetWindowLocation") else { return nil }
        return unsafeBitCast(symbol, to: SetWindowLocation.self)
    }()
    // WindowServer uses field 51 for the AppKit receiver. The two documented window-under-pointer fields are hit-test metadata.
    private static let windowNumber = CGEventField(rawValue: 51)
    static var canRouteEvents: Bool { setWindowLocation != nil && windowNumber != nil }
    static let senderPID = Int64(getpid())

    /// Addresses an owned event to its receiver. The caller supplies movement in the appropriate coordinate space.
    static func prepareForDelivery(_ event: CGEvent, at source: CGPoint, windowID: CGWindowID, frame: CGRect,
                                   hitWindowID: CGWindowID) -> Bool {
        guard let setWindowLocation, let windowNumber else { return false }
        event.location = source
        setWindowLocation(event, CGPoint(x: source.x - frame.minX, y: source.y - frame.minY))
        event.setIntegerValueField(windowNumber, value: Int64(windowID))
        event.setIntegerValueField(.mouseEventWindowUnderMousePointer, value: Int64(hitWindowID))
        event.setIntegerValueField(.mouseEventWindowUnderMousePointerThatCanHandleThisEvent, value: Int64(hitWindowID))
        // postToPid can return through the annotated session tap with the original sender PID.
        // Identify our copy before posting so even an overlapping output is mapped exactly once.
        event.setIntegerValueField(.eventSourceUnixProcessID, value: senderPID)
        return true
    }
}

/// A free cursor carries screen positions. A game can instead disconnect it from the mouse or warp it back to an anchor.
/// In those cases the original event, including its position relative to that anchor, belongs to the game.
struct PointerMotion {
    private var previousPoint: CGPoint?
    private var hasSeenEvent = false
    private var reportedWarp: CGPoint?
    private var warpAnchor: CGPoint?
    private var lastJumpDestination: CGPoint?
    private var lastWarp: CGEventTimestamp?
    private var remainder = CGVector.zero
    private(set) var isRelative = false

    /// Grace window for un-warped HID reports between two game frames (covers 15–30 FPS and brief hitches
    /// without blocking quick return to menu alignment once recentering stops).
    private static let warpGracePeriod: CGEventTimestamp = 90_000_000

    init(at point: CGPoint? = nil) {
        previousPoint = point
    }

    /// A game can also post menu hover events to itself. Remember a possible recenter until the
    /// actual mouse reports that it reached or moved from that point.
    mutating func observeGameMotion(_ event: CGEvent) {
        guard event.getDoubleValueField(.mouseEventDeltaX) == 0, event.getDoubleValueField(.mouseEventDeltaY) == 0,
              event.getDoubleValueField(.eventUnacceleratedPointerMovementX) == 0,
              event.getDoubleValueField(.eventUnacceleratedPointerMovementY) == 0 else {
            reportedWarp = nil
            return
        }
        reportedWarp = event.location
    }

    mutating func confirmGameWarp(at point: CGPoint, from origin: CGPoint? = nil, timestamp: CGEventTimestamp) {
        guard let anchor = reportedWarp else { return }
        reportedWarp = nil
        guard Self.near(anchor, point) || origin.map({ Self.near(anchor, $0) }) == true else { return }
        previousPoint = anchor
        hasSeenEvent = true
        warpAnchor = anchor
        lastJumpDestination = anchor
        lastWarp = timestamp
        isRelative = true
        remainder = .zero
    }

    /// Returns the movement for a positioned menu event, or nil to let the native motion through.
    mutating func movement(of event: CGEvent, mapping: PointerMapping, display: CGRect) -> CGVector? {
        let point = event.location
        let dx = event.getDoubleValueField(.mouseEventDeltaX)
        let dy = event.getDoubleValueField(.mouseEventDeltaY)
        let rawX = event.getDoubleValueField(.eventUnacceleratedPointerMovementX)
        let rawY = event.getDoubleValueField(.eventUnacceleratedPointerMovementY)
        let hasDelta = dx != 0 || dy != 0
        let motionX = dx == 0 ? rawX : dx
        let motionY = dy == 0 ? rawY : dy
        let hasMotion = motionX != 0 || motionY != 0
        confirmGameWarp(at: point, from: CGPoint(x: point.x - dx, y: point.y - dy), timestamp: event.timestamp)
        let previous = previousPoint
        let hadEvent = hasSeenEvent
        previousPoint = point
        hasSeenEvent = true

        // At a screen edge Quartz can report outward mouse motion while clamping the actual cursor.
        let clippedX = (point.x <= display.minX && motionX < 0) || (point.x >= display.maxX - 1 && motionX > 0)
        let clippedY = (point.y <= display.minY && motionY < 0) || (point.y >= display.maxY - 1 && motionY > 0)
        let pinned = point == previous && ((motionX != 0 && !clippedX) || (motionY != 0 && !clippedY))
        let origin = CGPoint(x: clippedX ? previous?.x ?? point.x : point.x - dx,
                             y: clippedY ? previous?.y ?? point.y : point.y - dy)
        let jumpTarget = hasDelta ? origin : point

        // Programmatic warps make `point - delta` (or `point` on a 0-delta warp) jump away from `previous`.
        // Preserve the last jump destination across multi-report frames so arbitrary/titlebar-shifted anchors
        // are recognized instead of overwritten by intermediate HID reports.
        let jumped = previous.map { !Self.near($0, origin, tolerance: 1.5) } ?? false
        let nearWindowCenter = Self.isWindowWarpCenter(jumpTarget, in: mapping.window)
        let nearDisplayCenter = Self.near(CGPoint(x: display.midX, y: display.midY), jumpTarget, tolerance: 4)
        let nearKnownAnchor = warpAnchor.map { Self.near($0, jumpTarget, tolerance: 2) } ?? false
        let nearLastJump = lastJumpDestination.map { Self.near($0, jumpTarget, tolerance: 2) } ?? false
        let zeroDeltaWarpInWindow = hadEvent && !hasMotion && mapping.window.contains(point)
        let warped = jumped && (nearWindowCenter || nearDisplayCenter || nearKnownAnchor
                                || nearLastJump || zeroDeltaWarpInWindow || (hadEvent && isRelative))
        if jumped {
            lastJumpDestination = jumpTarget
        }

        if pinned {
            isRelative = true
            // A 1-pt warp loop (`anchor -> anchor+1 -> warp -> anchor+1`) repeats `point == previous`
            // away from `warpAnchor` while `origin` stays at `warpAnchor`; keep the anchor in that case.
            if let anchor = warpAnchor, !Self.near(anchor, point, tolerance: 0.5),
               Self.near(anchor, origin, tolerance: 1.5) {
                lastWarp = event.timestamp
            } else {
                lastWarp = nil
                warpAnchor = nil
            }
        } else if warped {
            isRelative = true
            warpAnchor = jumpTarget
            lastWarp = event.timestamp
        } else if isRelative, let anchor = warpAnchor, hasMotion, Self.near(anchor, origin, tolerance: 2) {
            // Resuming motion directly from the warp anchor after a pause (> warpGracePeriod) starts a new
            // camera frame; keep relative mode active so the game can recenter without a menu-remap jump.
            lastWarp = event.timestamp
        } else if point != previous {
            // A recentering game may consume several HID reports between two frames.
            isRelative = lastWarp.map { event.timestamp >= $0 && event.timestamp - $0 < Self.warpGracePeriod } ?? false
            if !isRelative {
                lastWarp = nil
                warpAnchor = nil
            }
        }
        guard !isRelative else { remainder = .zero; return nil }

        // Quartz stores whole-point movement. Carry fractions across reports so a slow one-count move
        // at 2× or 3× still adds up to the right distance, including after reversing direction.
        // Consecutive free positions include sub-point motion and screen-edge clipping. Use the
        // event's own displacement across a gap so entering the picture cannot create a large delta.
        let travel: CGVector
        if let previous, !jumped, hadEvent || previous == point {
            travel = CGVector(dx: point.x - previous.x, dy: point.y - previous.y)
        } else {
            travel = CGVector(dx: dx, dy: dy)
        }
        let x = travel.dx * (mapping.window.width / mapping.output.width) + remainder.dx
        let y = travel.dy * (mapping.window.height / mapping.output.height) + remainder.dy
        let scaled = CGVector(dx: x.rounded(.toNearestOrEven), dy: y.rounded(.toNearestOrEven))
        remainder = CGVector(dx: x - scaled.dx, dy: y - scaled.dy)
        return scaled
    }

    private static func isWindowWarpCenter(_ point: CGPoint, in window: CGRect) -> Bool {
        // Windowed macOS games warp to the content-view center, shifted below `window.midY` by half the titlebar (~11–24 pt).
        let maxTitlebarShift = min(28, window.height * 0.25)
        return abs(point.x - window.midX) <= 4
            && point.y >= window.midY - 4
            && point.y <= window.midY + maxTitlebarShift
    }

    private static func near(_ a: CGPoint, _ b: CGPoint, tolerance: CGFloat = 1) -> Bool {
        // Locations can be fractional, while the corresponding Quartz movement fields are integers.
        abs(a.x - b.x) <= tolerance && abs(a.y - b.y) <= tolerance
    }
}
