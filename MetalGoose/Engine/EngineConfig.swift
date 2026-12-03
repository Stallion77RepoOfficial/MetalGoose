import Foundation

/// Everything the pipeline reads from the settings, as one immutable value. Every consumer
/// takes a single snapshot at the top of its unit of work, so a concurrent change cannot
/// tear the pipeline mid-frame.
struct EngineConfig: Equatable, Sendable {
    var upscaling = false
    var antiAliasing: AAMode = .off
    var frameGeneration: FrameGenMode = .off
    /// Presented images per captured frame the pipeline aims for: 2, the midpoint of each pair, or 4, its quarters.
    /// The multiplier is never downgraded (`GenerationSelector`): 4 requires the Neural Engine and reports
    /// unavailable otherwise; 2 uses the Neural Engine or MetalFX.
    var multiplier = 1
    var vsync = true
    /// Each image presented at the moment it is due, for a panel that can vary its refresh (VRR), rather than on a fixed
    /// refresh (`RenderDriver`).
    var variableRefresh = false
    var profile = Sharpening.balanced.profile
    var bufferDepth = GooseEngine.maxInFlight

    var generatesFrames: Bool { frameGeneration != .off }

    /// Sharpening is part of the upscale; with scaling off the image goes through untouched.
    var sharpness: Float { upscaling ? profile.sharpnessScale : 0 }
}
