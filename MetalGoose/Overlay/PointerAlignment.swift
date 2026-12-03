import AppKit
import CoreGraphics
import os

/// Routes physical mouse events over the magnified picture to the foreground window's corresponding coordinates.
final class PointerAlignment: @unchecked Sendable {
    static let shared = PointerAlignment()
    private init() {}

    private struct Scene: Sendable {
        let pid: pid_t
        let main: TargetWindow
        let children: [TargetWindow]
        let mapping: PointerMapping
        let display: CGRect
        let screenTop: CGFloat

        func mapping(for press: Press?) -> PointerMapping {
            guard let press, press.mainID != main.id else { return mapping }
            return press.mapping
        }
    }

    private struct State {
        var scene: Scene?
        var presses: [Int64: Press] = [:]
        var tap: CFMachPort?
        var generation: UInt64 = 0
        var motion = PointerMotion()
        var hoverGeneration: UInt64 = 0
    }

    /// The press, drag and release share an owner. Only the serial delivery queue reads or writes the receiver.
    private final class Press: @unchecked Sendable {
        let mainID: CGWindowID
        let mapping: PointerMapping
        var receiver: TargetWindow?

        init(scene: Scene) {
            mainID = scene.main.id
            mapping = scene.mapping
        }
    }

    private struct Input: @unchecked Sendable {
        let event: CGEvent // An owned copy, used only on the delivery queue.
        let scene: Scene
        let press: Press?
        let startsPress: Bool
        let usesNativePosition: Bool
        let generation: UInt64
        let hoverGeneration: UInt64?
    }

    private let state = OSAllocatedUnfairLock(uncheckedState: State())
    @MainActor private var tapThread: EventTapThread?
    private let delivery = DispatchQueue(label: "com.metalgoose.pointer-delivery", qos: .userInteractive)

    private static let types: [CGEventType] = [
        .mouseMoved, .leftMouseDown, .leftMouseUp, .leftMouseDragged, .rightMouseDown, .rightMouseUp,
        .rightMouseDragged, .otherMouseDown, .otherMouseUp, .otherMouseDragged, .scrollWheel
    ]

    @MainActor
    func update(pid: pid_t, main: TargetWindow, children: [TargetWindow], mapping: PointerMapping,
                display: CGRect, screenTop: CGFloat) {
        guard pid > 0, PointerMapping.canRouteEvents else { stop(); return }
        let scene = Scene(pid: pid, main: main, children: children, mapping: mapping, display: display, screenTop: screenTop)
        let needsBaseline = state.withLockUnchecked {
            $0.scene?.pid != pid || $0.scene?.main.id != main.id || $0.scene?.mapping != mapping || $0.scene?.display != display
        }
        let baseline = needsBaseline ? CGEvent(source: nil)?.location : nil
        let installed = state.withLockUnchecked { state in
            if state.scene?.pid != pid {
                state.presses.removeAll()
                state.generation &+= 1
            }
            if needsBaseline {
                state.motion = PointerMotion(at: baseline)
                state.hoverGeneration &+= 1
            }
            state.scene = scene
            return state.tap != nil
        }
        guard !installed else { return }
        let mask = Self.types.reduce(CGEventMask(0)) { $0 | (1 << CGEventMask($1.rawValue)) }
        let callback: CGEventTapCallBack = { _, type, event, context in
            guard let context else { return Unmanaged.passUnretained(event) }
            let alignment = Unmanaged<PointerAlignment>.fromOpaque(context).takeUnretainedValue()
            return alignment.handle(type, event) ? nil : Unmanaged.passUnretained(event)
        }
        // Let WindowServer and the game's own mouse confinement process the hardware event first.
        guard let tap = CGEvent.tapCreate(tap: .cgAnnotatedSessionEventTap, place: .tailAppendEventTap, options: .defaultTap,
                                          eventsOfInterest: mask, callback: callback,
                                          userInfo: Unmanaged.passUnretained(self).toOpaque()) else { return }
        state.withLockUnchecked { $0.tap = tap }
        let thread = EventTapThread(tap: tap)
        tapThread = thread
        thread.startServing()
    }

    @MainActor
    func stop() {
        let old = state.withLockUnchecked { state -> CFMachPort? in
            guard state.scene != nil || state.tap != nil else { return nil }
            let tap = state.tap
            state.tap = nil
            state.scene = nil
            state.presses.removeAll()
            state.generation &+= 1
            return tap
        }
        if let old {
            CFMachPortInvalidate(old)
            tapThread?.finishServing()
            tapThread = nil
        }
    }

    /// A session-wide event tap must return promptly, including when AppKit is busy opening a menu.
    /// Only accepted events go on the game's delivery queue. Everything outside the picture passes through.
    private func handle(_ type: CGEventType, _ event: CGEvent) -> Bool {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            let tap = state.withLockUnchecked { state in
                state.presses.removeAll()
                state.generation &+= 1
                state.motion = PointerMotion()
                return state.tap
            }
            if let tap { CGEvent.tapEnable(tap: tap, enable: true) }
            return false
        }
        let sourcePID = event.getIntegerValueField(.eventSourceUnixProcessID)
        guard sourcePID != PointerMapping.senderPID else { return false }
        let point = event.location
        let button = event.getIntegerValueField(.mouseEventButtonNumber)
        let down = type == .leftMouseDown || type == .rightMouseDown || type == .otherMouseDown
        let up = type == .leftMouseUp || type == .rightMouseUp || type == .otherMouseUp
        let drag = type == .leftMouseDragged || type == .rightMouseDragged || type == .otherMouseDragged
        let input = state.withLockUnchecked { state -> Input? in
            guard let scene = state.scene, state.tap != nil else { return nil }
            // Events generated by the game are already in its coordinates.
            if sourcePID == Int64(scene.pid) {
                if type == .mouseMoved || drag { state.motion.observeGameMotion(event) }
                return nil
            }
            if down { state.presses[button] = nil }
            var movement: CGVector?
            let owner = (drag || up) ? state.presses[button] : nil
            guard owner != nil || scene.mapping.output.contains(point) else {
                if type == .mouseMoved || drag {
                    // This tap also sees motion addressed to other apps. Only a report that
                    // actually crosses the picture's edge ends the game's motion sequence.
                    let origin = CGPoint(x: point.x - event.getDoubleValueField(.mouseEventDeltaX),
                                         y: point.y - event.getDoubleValueField(.mouseEventDeltaY))
                    if scene.mapping.output.contains(origin) {
                        state.motion = PointerMotion(at: point)
                        state.hoverGeneration &+= 1
                    }
                }
                return nil
            }
            let wasRelative = state.motion.isRelative
            if type == .mouseMoved || drag {
                movement = state.motion.movement(of: event, mapping: scene.mapping(for: owner), display: scene.display)
            } else {
                state.motion.confirmGameWarp(at: point, timestamp: event.timestamp)
            }
            if !wasRelative && state.motion.isRelative { state.hoverGeneration &+= 1 }
            let press: Press?
            if drag || up {
                guard let owner else { return nil }
                press = owner
                if up { state.presses[button] = nil }
            } else {
                guard !state.motion.isRelative else { return nil }
                press = down ? Press(scene: scene) : nil
            }
            guard let copy = event.copy() else { return nil }
            if let movement {
                copy.setDoubleValueField(.mouseEventDeltaX, value: movement.dx)
                copy.setDoubleValueField(.mouseEventDeltaY, value: movement.dy)
            }
            if down { state.presses[button] = press }
            return Input(event: copy, scene: scene, press: press, startsPress: down, usesNativePosition: state.motion.isRelative,
                         generation: state.generation, hoverGeneration: type == .mouseMoved ? state.hoverGeneration : nil)
        }
        guard let input else { return false }
        delivery.async { [self] in deliver(input) }
        return true
    }

    private func deliver(_ input: Input) {
        guard isCurrent(input) else { return }
        let scene = input.scene
        let mapping = scene.mapping(for: input.press)
        // A menu press can switch into mouse-look before its release. Finish that press in order,
        // with the position and deltas of the new mode.
        let source = input.usesNativePosition ? input.event.location : mapping.sourcePoint(at: input.event.location)
        let hit = scene.main.frame.contains(source) ? Self.hitWindow(at: source, scene: scene) : nil
        let receiver: TargetWindow
        if !input.startsPress, let owner = input.press?.receiver {
            receiver = scene.main.id == owner.id ? scene.main : scene.children.first { $0.id == owner.id } ?? owner
        } else if let hit {
            receiver = hit
            if input.startsPress { input.press?.receiver = hit }
        } else {
            return
        }
        guard PointerMapping.prepareForDelivery(input.event, at: source, windowID: receiver.id, frame: receiver.frame,
                                                hitWindowID: hit?.id ?? kCGNullWindowID),
              isCurrent(input) else { return }
        input.event.postToPid(scene.pid)
    }

    private func isCurrent(_ input: Input) -> Bool {
        state.withLockUnchecked { state in
            state.generation == input.generation && (input.hoverGeneration == nil || input.hoverGeneration == state.hoverGeneration)
        }
    }

    /// Most games use one surface. Ask AppKit to hit-test only where a child covers that surface, so a
    /// click-through tooltip cannot take a click intended for the menu below it.
    private static func hitWindow(at point: CGPoint, scene: Scene) -> TargetWindow {
        guard scene.children.contains(where: { $0.frame.contains(point) }) else { return scene.main }
        let cocoaPoint = CGPoint(x: point.x, y: scene.screenTop - point.y)
        let number = DispatchQueue.main.sync { NSWindow.windowNumber(at: cocoaPoint, belowWindowWithWindowNumber: 0) }
        return scene.children.first { Int($0.id) == number } ?? scene.main
    }
}

private final class EventTapThread: Thread, @unchecked Sendable {
    private let tap: CFMachPort
    private let running = DispatchSemaphore(value: 0)
    private var loop: CFRunLoop?

    init(tap: CFMachPort) {
        self.tap = tap
        super.init()
        name = "com.metalgoose.eventtap"
        qualityOfService = .userInteractive
    }

    override func main() {
        let current = CFRunLoopGetCurrent()!
        loop = current
        let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        CFRunLoopAddSource(current, source, .defaultMode)
        CGEvent.tapEnable(tap: tap, enable: true)
        running.signal()
        CFRunLoopRun()
        CFRunLoopRemoveSource(current, source, .defaultMode)
    }

    @MainActor
    func startServing() {
        start()
        running.wait()
    }

    @MainActor
    func finishServing() {
        guard let loop else { return }
        CFRunLoopStop(loop)
        CFRunLoopWakeUp(loop)
    }
}
