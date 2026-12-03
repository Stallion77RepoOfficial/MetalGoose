import Foundation
import os

/// Tracks drawable feedback across the render thread and Metal's presentation callbacks.
final class PresentationCounter: Sendable {
    struct Window: Sendable, Equatable {
        var images = 0
        var generated = 0
    }

    struct Submission: Sendable {
        fileprivate let epoch: Int
        fileprivate let number: UInt64
        fileprivate let image: PresentedImage
    }

    private struct State {
        var epoch = 0
        var number: UInt64 = 0
        var submitted: PresentedImage?
        var confirmed: PresentedImage?
        var confirmedNumber: UInt64 = 0
        var retryAfter: CFTimeInterval?
        var retryDelay = firstRetryDelay
        var window = Window()
    }
    private static let firstRetryDelay: CFTimeInterval = 1.0 / 60
    private let state = OSAllocatedUnfairLock(initialState: State())

    func submit(_ image: PresentedImage) -> Submission {
        state.withLock {
            if image != $0.submitted { $0.retryDelay = Self.firstRetryDelay }
            $0.submitted = image
            $0.number &+= 1
            $0.retryAfter = nil
            return Submission(epoch: $0.epoch, number: $0.number, image: image)
        }
    }

    /// A still window may never supply another capture. Retry its last drawable if the
    /// compositor dropped it. Repeated drops while occluded back off until content changes.
    func dropped(_ submission: Submission, at time: CFTimeInterval) {
        state.withLock {
            guard submission.epoch == $0.epoch, submission.number == $0.number,
                  submission.number > $0.confirmedNumber else { return }
            $0.retryAfter = time + $0.retryDelay
            $0.retryDelay = min(0.5, $0.retryDelay * 2)
        }
    }

    func retryDue(at time: CFTimeInterval) -> Bool {
        state.withLock { $0.retryAfter.map { time >= $0 } ?? false }
    }

    /// Returns whether this is a newly displayed image, or nil for obsolete feedback.
    func presented(_ submission: Submission, isGenerated: Bool) -> Bool? {
        state.withLock {
            guard submission.epoch == $0.epoch, submission.number > $0.confirmedNumber else { return nil }
            let isNew = submission.image != $0.confirmed
            $0.confirmed = submission.image
            $0.confirmedNumber = submission.number
            if submission.number == $0.number {
                $0.retryAfter = nil
                $0.retryDelay = Self.firstRetryDelay
            }
            if isNew {
                $0.window.images += 1
                if isGenerated { $0.window.generated += 1 }
            }
            return isNew
        }
    }

    func takeWindow() -> Window {
        state.withLock { defer { $0.window = Window() }; return $0.window }
    }

    func reset() {
        state.withLock { $0 = State(epoch: $0.epoch &+ 1) }
    }
}
