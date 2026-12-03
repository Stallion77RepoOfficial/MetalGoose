import CoreGraphics
import Foundation
@preconcurrency import Metal
import os

/// A HUD image is uploaded once and read by the render thread for each drawable.
final class OverlayGraphics: @unchecked Sendable {
    struct HUD: @unchecked Sendable {
        let texture: any MTLTexture
        let origin: CGPoint
        /// Held by the published snapshot and by every render command buffer sampling this HUD texture,
        /// so a new upload never overwrites a slot the GPU is still reading.
        let lease: BufferLease
    }

    struct Snapshot {
        var hud: HUD?
        var hudGeneration = 0
    }

    /// Up to `GooseEngine.maxInFlight` render command buffers, the active published snapshot, and one upload in flight.
    private static let slotCount = GooseEngine.maxInFlight + 2

    private let device: any MTLDevice
    private let state = OSAllocatedUnfairLock(uncheckedState: Snapshot())
    /// Where the HUD's images are turned into textures, in the order they were given, off the main thread.
    private let uploads = DispatchQueue(label: "com.metalgoose.graphics", qos: .userInitiated)
    /// Leased HUD textures & staging buffer confined to `uploads` so 1 Hz HUD refreshes never reallocate or race the GPU.
    private var hudTextures = [(any MTLTexture)?](repeating: nil, count: OverlayGraphics.slotCount)
    private var hudLeases = BufferLeasePool(capacity: OverlayGraphics.slotCount)
    private var hudBytes: [UInt8] = []

    init(device: any MTLDevice) {
        self.device = device
    }

    /// The HUD's image, with its top-left corner `origin` pixels from the drawable's; `nil` for none. It is drawn from the
    /// next image on whose texture is ready.
    func setHUD(_ image: CGImage?, origin: CGPoint) {
        uploads.async { [self] in
            guard let image else {
                state.withLockUnchecked {
                    $0.hud = nil
                    $0.hudGeneration &+= 1
                }
                hudTextures = [(any MTLTexture)?](repeating: nil, count: Self.slotCount)
                hudLeases = BufferLeasePool(capacity: Self.slotCount)
                hudBytes.removeAll(keepingCapacity: false)
                return
            }
            guard let uploaded = hudTexture(from: image) else { return }
            let nextHUD = HUD(texture: uploaded.texture, origin: origin, lease: uploaded.lease)
            state.withLockUnchecked {
                $0.hud = nextHUD
                $0.hudGeneration &+= 1
            }
        }
    }

    func snapshot() -> Snapshot { state.withLockUnchecked { $0 } }

    private func ensureHUDTexture(width: Int, height: Int) -> (texture: any MTLTexture, lease: BufferLease)? {
        guard let lease = hudLeases.acquire() else { return nil }
        let slot = lease.index
        if let existing = hudTextures[slot], existing.width == width, existing.height == height {
            return (existing, lease)
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: GPUContext.hudPixelFormat,
                                                                  width: width, height: height, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let created = device.makeTexture(descriptor: descriptor) else { return nil }
        hudTextures[slot] = created
        return (created, lease)
    }

    private func hudTexture(from image: CGImage) -> (texture: any MTLTexture, lease: BufferLease)? {
        let width = image.width, height = image.height
        let bytesPerRow = width * 4
        guard width > 0, height > 0, let target = ensureHUDTexture(width: width, height: height) else { return nil }
        let texture = target.texture

        // Fast path: upload directly when the CGImage already matches premultiplied BGRA8 sRGB.
        if image.bitsPerComponent == 8,
           image.bitsPerPixel == 32,
           image.bitmapInfo.contains(.byteOrder32Little),
           image.alphaInfo == .premultipliedFirst,
           image.colorSpace?.name == CGColorSpace.sRGB,
           let data = image.dataProvider?.data,
           let ptr = CFDataGetBytePtr(data),
           CFDataGetLength(data) >= image.bytesPerRow * height {
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                            withBytes: ptr, bytesPerRow: image.bytesPerRow)
            return target
        }

        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let byteCount = bytesPerRow * height
        if hudBytes.count != byteCount { hudBytes = [UInt8](repeating: 0, count: byteCount) }
        else { _ = hudBytes.withUnsafeMutableBytes { memset($0.baseAddress, 0, byteCount) } }

        let drawn = hudBytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: bytesPerRow, space: space,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                              | CGBitmapInfo.byteOrder32Little.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        hudBytes.withUnsafeBytes { bytes in
            guard let address = bytes.baseAddress else { return }
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                            withBytes: address, bytesPerRow: bytesPerRow)
        }
        return target
    }
}
