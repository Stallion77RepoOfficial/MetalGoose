import Foundation
import QuartzCore

/// Tracks target-follow updates sent to the capture stream and prevents unconfirmed or failed
/// updates from being marked as applied while rate-limiting retries.
struct FollowTracker<Target: Equatable> {

    static var retryCooldown: CFTimeInterval { 0.5 }
    static var inFlightTimeout: CFTimeInterval { 3.0 }

    private struct PendingRequest {
        let target: Target
        let sentAt: CFTimeInterval
    }

    private var applied: Target?
    private var inFlight: PendingRequest?
    private var lastFailed: Target?
    private var nextRetryAt: CFTimeInterval = 0

    mutating func seed(_ target: Target) {
        applied = target
        inFlight = nil
        lastFailed = nil
        nextRetryAt = 0
    }

    mutating func reset() {
        applied = nil
        inFlight = nil
        lastFailed = nil
        nextRetryAt = 0
    }

    mutating func shouldSend(_ target: Target, now: CFTimeInterval) -> Bool {
        if applied == target { return false }
        if let active = inFlight, active.target == target, now - active.sentAt < Self.inFlightTimeout {
            return false
        }
        if lastFailed == target, now < nextRetryAt { return false }
        inFlight = PendingRequest(target: target, sentAt: now)
        return true
    }

    mutating func complete(_ target: Target, succeeded: Bool, now: CFTimeInterval) {
        if inFlight?.target == target { inFlight = nil }
        if succeeded {
            applied = target
            if lastFailed == target { lastFailed = nil }
            nextRetryAt = 0
        } else {
            lastFailed = target
            nextRetryAt = now + Self.retryCooldown
        }
    }
}
