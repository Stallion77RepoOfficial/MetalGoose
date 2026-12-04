import Combine
import Foundation
@preconcurrency import VideoToolbox
import QuartzCore
import os

/// Builds and tracks the Neural Engine's compiled interpolation models.
///
/// macOS keeps compiled models per app signing identifier across app launches and rebuilds.
/// `NeuralModelStore` persists which shapes have been compiled under the current macOS build so
/// launches never re-run `VTFrameProcessor` session builds unnecessarily. Background builds for
/// newly discovered custom window sizes are strictly paused while a scaling session is active so
/// `anecompilerd` / `VideoProcessing` never competes with live frame capture or interpolation.
enum NeuralModelCache {

    /// How long idle background builds wait for the rung a session is actively starting.
    private static let servingWait: CFTimeInterval = 10

    private struct State {
        var loaded = false
        var queue: [NeuralSizes.Size] = []
        /// Built under the current OS/bundle stamp, persisted via `NeuralModelStore`.
        var built: Set<NeuralSizes.Size> = []
        var working = false
        var startingSessions = 0
        var sessionActive = false
        var manualCompiling = false
        var awaited: NeuralSizes.Size?
        var awaitedUntil: CFTimeInterval = 0
    }

    private static let condition = NSCondition()
    nonisolated(unsafe) private static var state = State()
    private static let worker = DispatchQueue(label: "com.metalgoose.neural.models", qos: .utility)
    private static let compilerQueue = DispatchQueue(label: "com.metalgoose.neural.precompile", qos: .userInitiated)

    private static var currentStamp: String {
        NeuralModelStore.cacheStamp(bundleID: MetalCache.bundleIdentifier)
    }

    private static func ensureLoadedLocked() {
        guard !state.loaded else { return }
        state.loaded = true
        state.built = NeuralModelStore.loadCompiled(stamp: currentStamp)
    }

    private static func withState<T>(_ body: (inout State) -> T) -> T {
        condition.lock()
        defer { condition.unlock() }
        ensureLoadedLocked()
        return body(&state)
    }

    /// The configuration every session is started with, here and in `NeuralInterpolator`: a model is built for a
    /// configuration, not only a size.
    static func configuration(for size: NeuralSizes.Size) -> VTLowLatencyFrameInterpolationConfiguration? {
        // Configured for the quarters, which a call for the midpoint alone takes as well and at the same cost,
        // so that going from two steps to four does not mean a new session.
        VTLowLatencyFrameInterpolationConfiguration(frameWidth: size.width, frameHeight: size.height, numberOfInterpolatedFrames: 2)
    }

    /// Whether the machine supports VideoToolbox Neural Engine interpolation.
    static var isSupported: Bool { NeuralInterpolator.limits != nil }

    /// Whether all required ladder shapes are already compiled for the current macOS build.
    static var isReady: Bool {
        guard let limits = NeuralInterpolator.limits else { return true }
        let required = NeuralModelStore.requiredSizes(limits: limits)
        return withState { NeuralModelStore.isReady(compiled: $0.built, required: required) }
    }

    /// Pauses background compilation during an active scaling session and resumes once idle.
    static func setSessionActive(_ active: Bool) {
        withState { state in
            state.sessionActive = active
            if !active { condition.broadcast() }
        }
    }

    /// Headless service launch warm-up: only compiles required/remembered shapes that are not already
    /// persisted as compiled for this macOS build, and pauses immediately if a scaling session starts.
    static func buildMissingAtLaunch() {
        guard let limits = NeuralInterpolator.limits else { return }
        let targets = NeuralModelStore.compilationTargets(limits: limits, remembered: NeuralModelStore.loadRemembered())
        enqueue(targets, after: nil)
    }

    /// Whether a session at this size starts at once: its model has been built for this OS/app stamp.
    static func isBuilt(_ size: NeuralSizes.Size) -> Bool {
        withState { $0.built.contains(size) }
    }

    /// Remembers a frame size's custom ladder rungs and queues uncompiled ones for idle time after
    /// the session ends (never compiling while the session is actively capturing/presenting).
    static func prepare(_ ladder: [NeuralSizes.Size], serving: NeuralSizes.Size?) {
        NeuralModelStore.saveRemembered(ladder)
        enqueue(ladder.filter { $0 != serving }, after: serving)
    }

    /// Marks an explicit live session start (including its trial call) so background builds never
    /// collide with it. Only persists `size` when `record` returns true.
    static func starting<T>(_ size: NeuralSizes.Size, record: (T) -> Bool = { _ in true },
                            _ start: () throws -> T) rethrows -> T {
        withState { $0.startingSessions += 1 }
        defer {
            withState {
                $0.startingSessions -= 1
                condition.broadcast()
            }
        }
        let result = try start()
        if record(result) {
            recordBuilt(size)
        }
        return result
    }

    /// Compiles all required ladder shapes and remembered custom sizes sequentially at high priority,
    /// reporting progress after each model so the UI can display a live percentage bar.
    static func compileAll(onProgress: @escaping @Sendable (_ completed: Int, _ total: Int) -> Void,
                           completion: @escaping @Sendable (_ succeeded: Int, _ total: Int, _ ready: Bool) -> Void) {
        guard let limits = NeuralInterpolator.limits else {
            completion(0, 0, true)
            return
        }
        let targets = NeuralModelStore.compilationTargets(limits: limits, remembered: NeuralModelStore.loadRemembered())
        guard !targets.isEmpty else {
            completion(0, 0, true)
            return
        }

        let started = withState { state -> Bool in
            guard !state.manualCompiling, !state.sessionActive else { return false }
            state.manualCompiling = true
            let targetSet = Set(targets)
            state.queue.removeAll { targetSet.contains($0) }
            condition.broadcast()
            return true
        }
        guard started else {
            completion(0, 0, isReady)
            return
        }

        compilerQueue.async {
            var succeeded = 0
            let total = targets.count
            onProgress(0, total)
            for (index, size) in targets.enumerated() {
                if compileOne(size) {
                    succeeded += 1
                    recordBuilt(size)
                }
                onProgress(index + 1, total)
            }
            let ready = withState { state -> Bool in
                state.manualCompiling = false
                condition.broadcast()
                return NeuralModelStore.isReady(compiled: state.built,
                                                required: NeuralModelStore.requiredSizes(limits: limits))
            }
            completion(succeeded, total, ready)
        }
    }

    // MARK: - Building

    private static func recordBuilt(_ size: NeuralSizes.Size) {
        let stamp = currentStamp
        withState { state in
            if state.built.insert(size).inserted {
                NeuralModelStore.saveCompiled(state.built, stamp: stamp)
            }
            condition.broadcast()
        }
    }

    private static func enqueue(_ sizes: [NeuralSizes.Size], after serving: NeuralSizes.Size?) {
        let starts = withState { state -> Bool in
            let fresh = sizes.filter { !state.built.contains($0) }
            guard !fresh.isEmpty else { return false }
            state.queue = fresh + state.queue.filter { !fresh.contains($0) }
            if let serving {
                state.awaited = serving
                state.awaitedUntil = CACurrentMediaTime() + servingWait
            }
            condition.broadcast()
            guard !state.working, !state.queue.isEmpty else { return false }
            state.working = true
            return true
        }
        if starts {
            worker.async {
                while let size = next() {
                    if compileOne(size) { recordBuilt(size) }
                }
            }
        }
    }

    /// The next size to build once idle (no active scaling session, no starting session, no manual compile).
    private static func next() -> NeuralSizes.Size? {
        condition.lock()
        defer { condition.unlock() }
        ensureLoadedLocked()
        while true {
            if state.sessionActive || state.startingSessions > 0 || state.manualCompiling {
                condition.wait()
                continue
            }
            if let awaited = state.awaited {
                let remaining = state.awaitedUntil - CACurrentMediaTime()
                if !state.built.contains(awaited), remaining > 0 {
                    condition.wait(until: Date(timeIntervalSinceNow: remaining))
                    continue
                }
                state.awaited = nil
            }
            while !state.queue.isEmpty {
                let size = state.queue.removeFirst()
                if !state.built.contains(size) { return size }
            }
            state.working = false
            return nil
        }
    }

    /// Starts a session at the size and ends it: returns true only when `startSession` succeeded.
    private static func compileOne(_ size: NeuralSizes.Size) -> Bool {
        guard let configuration = configuration(for: size) else { return false }
        let session = VTFrameProcessor()
        do { try session.startSession(configuration: configuration) } catch { return false }
        session.endSession()
        return true
    }
}

/// Main-actor state driving the Neural Engine model precompilation button, progress bar, and app lock.
@MainActor
final class NeuralModelPrecompiler: ObservableObject {

    let isSupported: Bool
    @Published private(set) var isReady: Bool
    @Published private(set) var isCompiling = false
    @Published private(set) var progress: Double
    @Published private(set) var completedCount = 0
    @Published private(set) var totalCount = 0
    private var errorHandler: ((String) -> Void)?

    var percent: Int { Int((progress * 100).rounded()) }

    init() {
        let supported = NeuralModelCache.isSupported
        let ready = NeuralModelCache.isReady
        self.isSupported = supported
        self.isReady = !supported || ready
        self.progress = (!supported || ready) ? 1.0 : 0.0
    }

    /// Compiles (or recompiles) all Neural Engine model shapes and unlocks scaling at 100%.
    func compile(onError: ((String) -> Void)? = nil) {
        guard isSupported, !isCompiling else { return }
        errorHandler = onError
        isCompiling = true
        progress = 0
        completedCount = 0
        totalCount = 0

        NeuralModelCache.compileAll(
            onProgress: { [weak self] completed, total in
                Task { @MainActor in
                    guard let self else { return }
                    self.completedCount = completed
                    self.totalCount = total
                    self.progress = total > 0 ? Double(completed) / Double(total) : 1.0
                }
            },
            completion: { [weak self] succeeded, total, ready in
                Task { @MainActor in
                    guard let self else { return }
                    self.completedCount = total
                    self.totalCount = total
                    self.progress = 1.0
                    try? await Task.sleep(for: .milliseconds(250))
                    self.isCompiling = false
                    let handler = self.errorHandler
                    self.errorHandler = nil
                    if ready || succeeded > 0 {
                        self.isReady = true
                    } else {
                        self.progress = 0
                        handler?(String(localized: "Failed to compile Neural Engine models. Try again or restart macOS."))
                    }
                }
            }
        )
    }
}
