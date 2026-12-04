import Foundation
import CoreVideo
import IOSurface
import Darwin

/// A cheap fingerprint of a captured surface: a hash that selects candidates for exact
/// duplicate verification, and a coarse luma grid that tells how
/// far the picture moved.
///
/// Generic by construction: ScreenCaptureKit's own dirty rectangles are not used, because
/// many apps never report empty ones, so a frame that did not change cannot be told apart
/// by them. Whether pixels differ is the only signal every app supports.
enum FrameSampler {
    private static let gridSize = 64
    static let lumaCount = gridSize * gridSize

    /// A fixed sample budget, deliberately not derived from the frame size: this runs on the
    /// capture thread for every frame, so its cost must stay flat as resolution rises. A
    /// frame whose signature matches is verified against the retained preceding surface;
    /// detail between grid points must not be discarded as a duplicate.
    private static let blockSpan = 2

    struct Result {
        let signature: UInt64
        let contentCount: ContentResolution.Count?
        let matchesPrevious: Bool
    }

    /// Verify equal fingerprints against retained pixels (BGRA8 or RGBA16Float) without an image copy.
    /// Padding is excluded and different strides are supported.
    static func isIdentical(_ surface: IOSurfaceRef, to previous: IOSurfaceRef) -> Bool {
        let width = IOSurfaceGetWidth(surface), height = IOSurfaceGetHeight(surface)
        guard width == IOSurfaceGetWidth(previous), height == IOSurfaceGetHeight(previous),
              IOSurfaceGetPixelFormat(surface) == IOSurfaceGetPixelFormat(previous),
              width > 0, height > 0 else { return false }
        if IOSurfaceGetID(surface) == IOSurfaceGetID(previous) { return true }
        let bytesPerElement = IOSurfaceGetBytesPerElement(surface)
        guard bytesPerElement > 0,
              IOSurfaceLock(surface, .readOnly, nil) == 0 else { return false }
        defer { IOSurfaceUnlock(surface, .readOnly, nil) }
        return compareAlreadyLocked(surface: surface, width: width, height: height,
                                    bytesPerElement: bytesPerElement,
                                    bytesPerRow: IOSurfaceGetBytesPerRow(surface),
                                    base: IOSurfaceGetBaseAddress(surface),
                                    to: previous)
    }

    /// Samples `surface` into a caller-owned `luma` buffer (`lumaCount` bytes) under a single IOSurface lock,
    /// optionally running `ContentResolution.count` on the same locked base pointer. Supports both 8-bit BGRA and
    /// 16-bit half-float HDR surfaces.
    static func sample(_ surface: IOSurfaceRef, luma: inout [UInt8],
                       testContent: Bool = false) -> (signature: UInt64, contentCount: ContentResolution.Count?)? {
        guard let result = sample(surface, previous: nil, lastSignature: nil,
                                  luma: &luma, testContent: testContent) else { return nil }
        return (result.signature, result.contentCount)
    }

    /// Samples `surface` and (when `signature == lastSignature` and `previous` is provided) verifies exact
    /// pixel equality under the same single `IOSurfaceLock` on `surface`, avoiding a second lock/unlock
    /// round-trip on every repeated frame.
    static func sample(_ surface: IOSurfaceRef, previous: IOSurfaceRef?, lastSignature: UInt64?,
                       luma: inout [UInt8], testContent: Bool = false) -> Result? {
        guard IOSurfaceLock(surface, .readOnly, nil) == kIOReturnSuccess else { return nil }
        defer { IOSurfaceUnlock(surface, .readOnly, nil) }

        let width = IOSurfaceGetWidth(surface)
        let height = IOSurfaceGetHeight(surface)
        let bytesPerRow = IOSurfaceGetBytesPerRow(surface)
        let pixelFormat = IOSurfaceGetPixelFormat(surface)
        let isHDR = pixelFormat == kCVPixelFormatType_64RGBAHalf
        let bytesPerElement = isHDR ? 8 : 4
        let minimumRowBytes = width * bytesPerElement
        guard width > 0, height > 0, bytesPerRow >= minimumRowBytes else { return nil }

        if luma.count != lumaCount { luma = [UInt8](repeating: 0, count: lumaCount) }

        let rawBase = IOSurfaceGetBaseAddress(surface)
        let blockArea = blockSpan * blockSpan
        var hash: UInt64 = 0xcbf29ce484222325

        // Stack-allocated precomputed x and x+1 offsets avoid heap allocations and per-pixel bounds clamps.
        let contentCount: ContentResolution.Count? = withUnsafeTemporaryAllocation(of: Int.self, capacity: gridSize * 2) { coords in
            let x0Buf = coords.baseAddress!
            let x1Buf = x0Buf + gridSize
            let maxX = width - 1
            for gx in 0..<gridSize {
                let x = maxX * gx / (gridSize - 1)
                x0Buf[gx] = x * 4
                x1Buf[gx] = min(maxX, x + 1) * 4
            }

            if isHDR {
                let halfBase = rawBase.assumingMemoryBound(to: UInt16.self)
                let halfsPerRow = bytesPerRow / 2
                @inline(__always)
                func hdrLuma(_ p: UnsafePointer<UInt16>) -> Int {
                    let r = Float(Float16(bitPattern: p[0]))
                    let g = Float(Float16(bitPattern: p[1]))
                    let b = Float(Float16(bitPattern: p[2]))
                    let raw = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    let linear = raw.isFinite ? max(0 as Float, raw) : 0
                    let perceptual = sqrt(linear / (1.0 + linear))
                    return Int(min(255.0, perceptual * 255.0))
                }

                luma.withUnsafeMutableBufferPointer { lumaBuffer in
                    let maxY = height - 1
                    for gy in 0..<gridSize {
                        let y = maxY * gy / (gridSize - 1)
                        let y1 = min(maxY, y + 1)
                        let row0 = halfBase + y * halfsPerRow
                        let row1 = halfBase + y1 * halfsPerRow
                        let rowBase = gy * gridSize

                        for gx in 0..<gridSize {
                            let o0 = x0Buf[gx]
                            let o1 = x1Buf[gx]
                            let p00 = row0 + o0
                            let value = UnsafeRawPointer(p00).loadUnaligned(as: UInt64.self)
                            hash = (hash ^ value) &* 0x100000001b3

                            let sum = hdrLuma(p00)
                                    + hdrLuma(row0 + o1)
                                    + hdrLuma(row1 + o0)
                                    + hdrLuma(row1 + o1)
                            lumaBuffer[rowBase + gx] = UInt8(min(255, sum / blockArea))
                        }
                    }
                }

                return testContent && width >= 8 && height >= 8
                    ? ContentResolution.countFloat16(halfBase, width: width, height: height, bytesPerRow: bytesPerRow)
                    : nil
            }

            let base = rawBase.assumingMemoryBound(to: UInt8.self)
            @inline(__always)
            func bgraLuma(_ px: UInt32) -> Int {
                Int((((px >> 16) & 0xFF) * 54 + ((px >> 8) & 0xFF) * 183 + (px & 0xFF) * 19) >> 8)
            }

            luma.withUnsafeMutableBufferPointer { lumaBuffer in
                let maxY = height - 1
                for gy in 0..<gridSize {
                    let y = maxY * gy / (gridSize - 1)
                    let y1 = min(maxY, y + 1)
                    let row0 = rawBase + y * bytesPerRow
                    let row1 = rawBase + y1 * bytesPerRow
                    let rowBase = gy * gridSize

                    for gx in 0..<gridSize {
                        let o0 = x0Buf[gx]
                        let o1 = x1Buf[gx]
                        let px00 = row0.loadUnaligned(fromByteOffset: o0, as: UInt32.self)
                        hash = (hash ^ UInt64(px00)) &* 0x100000001b3

                        let px01 = row0.loadUnaligned(fromByteOffset: o1, as: UInt32.self)
                        let px10 = row1.loadUnaligned(fromByteOffset: o0, as: UInt32.self)
                        let px11 = row1.loadUnaligned(fromByteOffset: o1, as: UInt32.self)
                        let sum = bgraLuma(px00) + bgraLuma(px01) + bgraLuma(px10) + bgraLuma(px11)
                        lumaBuffer[rowBase + gx] = UInt8(min(255, sum / blockArea))
                    }
                }
            }

            return testContent && width >= 8 && height >= 8
                ? ContentResolution.count(base, width: width, height: height, bytesPerRow: bytesPerRow)
                : nil
        }

        let matchesPrevious: Bool
        if let previous, let lastSignature, hash == lastSignature {
            matchesPrevious = compareAlreadyLocked(surface: surface, width: width, height: height,
                                                   bytesPerElement: bytesPerElement,
                                                   bytesPerRow: bytesPerRow, base: rawBase, to: previous)
        } else {
            matchesPrevious = false
        }
        return Result(signature: hash, contentCount: contentCount, matchesPrevious: matchesPrevious)
    }

    private static func compareAlreadyLocked(surface: IOSurfaceRef, width: Int, height: Int,
                                             bytesPerElement: Int, bytesPerRow: Int,
                                             base current: UnsafeMutableRawPointer,
                                             to previous: IOSurfaceRef) -> Bool {
        guard width == IOSurfaceGetWidth(previous), height == IOSurfaceGetHeight(previous),
              IOSurfaceGetPixelFormat(surface) == IOSurfaceGetPixelFormat(previous) else { return false }
        if IOSurfaceGetID(surface) == IOSurfaceGetID(previous) { return true }
        guard IOSurfaceLock(previous, .readOnly, nil) == 0 else { return false }
        defer { IOSurfaceUnlock(previous, .readOnly, nil) }

        let oldStride = IOSurfaceGetBytesPerRow(previous)
        let bytes = width * bytesPerElement
        guard bytesPerRow >= bytes, oldStride >= bytes else { return false }
        let old = IOSurfaceGetBaseAddress(previous)

        // Spot-check 8 distributed rows first to reject hash collisions in microseconds before scanning megabytes.
        if height >= 16 {
            for probe in 0..<8 {
                let y = (height - 1) * probe / 7
                if memcmp(current + y * bytesPerRow, old + y * oldStride, bytes) != 0 { return false }
            }
        }
        if bytesPerRow == bytes, oldStride == bytes { return memcmp(current, old, bytes * height) == 0 }
        for y in 0..<height where memcmp(current + y * bytesPerRow, old + y * oldStride, bytes) != 0 { return false }
        return true
    }
}
