import Foundation
@preconcurrency import Metal
import os

/// A capture that has been through the capture path and is waiting to be shown or used to
/// generate something.
struct FrameHistory: TimedFrame {
    let texture: any MTLTexture
    /// The ring slot the texture is, held by the ring and by every command buffer that reads it until that has run, so
    /// that the capture path never writes a slot another lane may still be reading (`GPULane`).
    let lease: BufferLease
    /// Where on the capture lane the texture is written (`GPULane.submitted`): a reader on another lane waits for it.
    let written: UInt64
    /// When the capture reached the pipeline. It names the capture: the engines publish its pair's images under it, and
    /// measure their latency from it.
    let timestamp: CFTimeInterval
    /// When the compositor showed it — ScreenCaptureKit's presentation time — on the same clock: the moment its content
    /// stands for, on the display's refresh grid, without the wander of its delivery. The render clock plans on this.
    let presentationTime: CFTimeInterval
    let isSceneCut: Bool
    let validity: WorkValidity
    /// How the capture's content, drawn at half the window's pixels and taken back to its own size, was magnified to them:
    /// what the overlay magnifies it with again where it shows it at the window's pixels (`RenderPipeline`).
    var magnification: ContentResolution.Magnification? = nil
}

/// The most recent captures, oldest first.
///
/// The render clock samples at most one capture interval behind the newest frame, so two
/// entries always bracket it; the rest is headroom for captures still in flight behind the
/// one being read.
final class FrameRing: @unchecked Sendable {
    static let capacity = max(6, GooseEngine.maxInFlight + 3)

    private let frames = OSAllocatedUnfairLock<[FrameHistory]>(uncheckedState: [])

    func push(_ frame: FrameHistory) {
        frames.withLockUnchecked {
            $0.append(frame)
            if $0.count > Self.capacity { $0.removeFirst() }
        }
    }

    func snapshot() -> [FrameHistory] {
        frames.withLockUnchecked { $0.filter { $0.validity.isValid } }
    }

    func snapshot(into destination: inout [FrameHistory]) {
        destination.removeAll(keepingCapacity: true)
        frames.withLockUnchecked { stored in
            for frame in stored where frame.validity.isValid {
                destination.append(frame)
            }
        }
    }

    func clear() {
        frames.withLockUnchecked { $0.removeAll() }
    }

    func keepLatestOnly() {
        frames.withLockUnchecked { stored in
            if let latest = stored.last(where: { $0.validity.isValid }) {
                stored = [latest]
            } else {
                stored.removeAll()
            }
        }
    }
}
