import AppKit
import QuartzCore

/// The click-through overlay presents the captured image in a Metal layer.
final class OverlayView: NSView {

    /// What the engine presents into.
    let metalLayer = CAMetalLayer()

    /// How the captured app magnified its content, drawn at one pixel a point, to the window's pixels; nil where its content
    /// is the window's pixels. The drawable is then at the content's resolution, and the window server magnifies it the same
    /// way: the picture as the app's own window showed it, and measured, 2 to 10 points of the whole GPU less at 54 to 120
    /// images a second than drawing all the window's pixels, with variable refresh and pacing as they were.
    var contentMagnification: ContentResolution.Magnification? {
        didSet {
            guard contentMagnification != oldValue else { return }
            metalLayer.magnificationFilter = contentMagnification == .nearest ? .nearest : .linear
            updateDrawableSize()
        }
    }

    /// Pixels a point the engine draws at.
    var drawableScale: CGFloat { contentMagnification == nil ? window?.backingScaleFactor ?? 1 : 1 }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
    }

    required init?(coder: NSCoder) { fatalError("OverlayView is created in code") }

    override func makeBackingLayer() -> CALayer { metalLayer }

    // MARK: - Drawable size

    /// The drawable is exactly the view in pixels, so presentation is 1:1 — a drawable at any other
    /// size would be resampled by the compositor on top of the pipeline's own upscale; or its points, where the content is
    /// drawn at one pixel a point (`contentMagnification`).
    private func updateDrawableSize() {
        let scale = drawableScale
        metalLayer.contentsScale = scale
        let size = CGSize(width: bounds.width * scale, height: bounds.height * scale)
        guard size.width > 0, size.height > 0, metalLayer.drawableSize != size else { return }
        metalLayer.drawableSize = size
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        updateDrawableSize()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateDrawableSize()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateDrawableSize()
    }
}
