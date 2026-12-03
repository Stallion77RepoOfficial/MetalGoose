import Foundation

/// Single-slot latest-wins mailbox between capture arrival and the serial processing queue.
///
/// Tracks `drainScheduled` and sticky `pendingSceneCut` independently from whether a frame is
/// currently waiting so that frames arriving while hidden or across failed/dropped frames never
/// strand future sessions or drop scene cuts.
struct CaptureMailbox<Frame> {

    struct EnqueueResult {
        let superseded: Bool
        let shouldScheduleDrain: Bool
    }

    private(set) var pending: Frame?
    private(set) var drainScheduled = false
    private(set) var pendingSceneCut = false

    mutating func enqueue(_ frame: Frame, isSceneCut: Bool, presenting: Bool) -> EnqueueResult {
        let superseded = pending != nil
        pending = frame
        if isSceneCut { pendingSceneCut = true }
        let shouldSchedule = presenting && !drainScheduled
        if shouldSchedule { drainScheduled = true }
        return EnqueueResult(superseded: superseded, shouldScheduleDrain: shouldSchedule)
    }

    mutating func takeNext(presenting: Bool) -> (frame: Frame, isSceneCut: Bool)? {
        guard presenting, let frame = pending else {
            drainScheduled = false
            return nil
        }
        pending = nil
        let cut = pendingSceneCut
        pendingSceneCut = false
        return (frame, cut)
    }

    mutating func armSceneCut() {
        pendingSceneCut = true
    }

    mutating func resumeDrainIfNeeded() -> Bool {
        guard pending != nil, !drainScheduled else { return false }
        drainScheduled = true
        return true
    }

    mutating func discardPending() {
        pending = nil
        pendingSceneCut = false
    }
}
