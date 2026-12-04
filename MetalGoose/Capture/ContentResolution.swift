import Foundation

/// Whether a window's content is drawn at half the window's pixels — one pixel a point on a display of two, as an app that
/// is not drawn for Retina displays is — and magnified to them.
///
/// The magnification is one of two kinds, and each leaves a relation between neighbouring pixels that detail drawn at the
/// display's own pixels does not keep to:
/// - Bilinear, samples a quarter and three quarters of the way between the content's, as the window server magnifies a
///   layer: measured, a one-pixel checkerboard drawn at one pixel a point came out at 159 and 96 at two, 0.625 and 0.375 of
///   255. Every content pixel `q[i]` is then given exactly by either neighbouring pair: `3·P[2i+1] − P[2i+2] =
///   3·P[2i] − P[2i−1] = 2·q[i]`.
/// - Nearest, each content pixel a block of two by two: `P[2i] = P[2i+1]`. A game under Wine without its Retina mode was
///   this, measured: every 2x2 block of its captured text was one colour.
///
/// Both across and down. Where a picture's edges all keep to one of them, the content is had back from it exactly
/// (`demagnifyNearest`, `demagnifyBilinear`), at a quarter of the pixels.
enum ContentResolution {

    /// How content drawn at half a window's pixels was magnified to them, which says how it is had back exactly.
    enum Magnification: Sendable, Equatable {
        case nearest
        case bilinear
    }

    enum Verdict: Equatable {
        /// Drawn at half the window's pixels, and magnified so.
        case half(Magnification)
        /// Detail at the window's own pixels.
        case full
        /// Too few edges to tell, or too many that do not keep to either relation to be sure either way.
        case undecided
    }

    /// The places that can tell, and those of them that do not keep to a bilinear magnification's relation, and to a nearest
    /// one's.
    struct Count: Equatable {
        var edges = 0
        var breaks = 0
        var nearestBreaks = 0
    }

    struct Tracker {
        static let initialInterval = 30
        static let confirmingInterval = 15
        static let steadyInterval = 600
        static let cutCooldown = 15
        static let steadyCutCooldown = 120
        static let confirmationHits = 2

        private(set) var magnification: Magnification?
        private var hasVerdict = false
        private var hasTested = false
        private var pendingVerdict: Verdict?
        private var pendingHits = 0
        private var framesSinceTest = 0
        private var retestRequested = false

        mutating func reset() {
            magnification = nil
            hasVerdict = false
            hasTested = false
            pendingVerdict = nil
            pendingHits = 0
            framesSinceTest = 0
            retestRequested = false
        }

        mutating func noteSceneCut() {
            retestRequested = true
        }

        mutating func shouldTestNextFrame() -> Bool {
            if !hasTested {
                hasTested = true
                framesSinceTest = 0
                retestRequested = false
                return true
            }
            framesSinceTest += 1
            let activeCutCooldown = (hasVerdict && pendingVerdict == nil) ? Self.steadyCutCooldown : Self.cutCooldown
            if retestRequested && framesSinceTest >= activeCutCooldown {
                retestRequested = false
                framesSinceTest = 0
                return true
            }
            let interval = !hasVerdict ? Self.initialInterval : (pendingVerdict != nil ? Self.confirmingInterval : Self.steadyInterval)
            if framesSinceTest >= interval {
                framesSinceTest = 0
                retestRequested = false
                return true
            }
            return false
        }

        mutating func record(_ verdict: Verdict) -> Bool {
            guard verdict != .undecided else { return false }
            let targetMagnification: Magnification? = {
                if case .half(let magnification) = verdict { return magnification }
                return nil
            }()
            if !hasVerdict {
                hasVerdict = true
                pendingVerdict = nil
                pendingHits = 0
                let changed = magnification != targetMagnification
                magnification = targetMagnification
                return changed
            }
            if targetMagnification == magnification {
                pendingVerdict = nil
                pendingHits = 0
                return false
            }
            if pendingVerdict == verdict {
                pendingHits += 1
                if pendingHits >= Self.confirmationHits {
                    magnification = targetMagnification
                    pendingVerdict = nil
                    pendingHits = 0
                    return true
                }
                return false
            }
            pendingVerdict = verdict
            pendingHits = 1
            return false
        }
    }

    /// Rows and columns looked at: one in `stride`, so that the test costs a fixed share of the frame.
    private static let stride = 8
    /// How far apart neighbours are, in 8-bit steps of luma, for the place to be an edge that can tell.
    private static let edge = 24
    /// How far apart the two estimates of a content pixel may be, in 8-bit steps of twice its luma: rounding each channel of
    /// the magnified picture to eight bits moves the difference by up to 4.
    private static let tolerance = 6
    /// Nearest-neighbour magnification repeats each content pixel as a 2x2 block, so the two pixels differ by at most 1 luma step.
    private static let nearestTolerance = 1
    private static let fewestEdges = 500

    static func verdict(of count: Count) -> Verdict {
        guard count.edges >= fewestEdges else { return .undecided }
        let magnification: Magnification = count.nearestBreaks <= count.breaks ? .nearest : .bilinear
        let share = Double(min(count.breaks, count.nearestBreaks)) / Double(count.edges)
        if share <= 0.01 { return .half(magnification) }
        if share >= 0.05 { return .full }
        return .undecided
    }

    /// Evaluates BGRA8 surfaces in a single cache-friendly row-major sweep: horizontal lines are tested on every
    /// `stride`-th row and vertical columns are accumulated in a 4-row L1-resident ring buffer, producing
    /// bit-identical counts without strided vertical cache misses.
    static func count(_ base: UnsafePointer<UInt8>, width: Int, height: Int, bytesPerRow: Int) -> Count {
        guard width >= 2, height >= 2 else { return Count() }
        let edge = Self.edge * 256
        let bilinearTolerance = Self.tolerance * 256
        let nearestTolerance = Self.nearestTolerance * 256
        let colCount = (width + stride - 1) / stride
        let maxVerticalY = height >= 6 ? (height / 2 - 1) * 2 : 0
        let horizPairs = max(0, width / 2 - 2)
        var count = Count()

        @inline(__always)
        func bgraLuma(_ rawRow: UnsafeRawPointer, _ x: Int) -> Int {
            let px = rawRow.loadUnaligned(fromByteOffset: x * 4, as: UInt32.self)
            return Int((px >> 16) & 0xFF) * 54 + Int((px >> 8) & 0xFF) * 183 + Int(px & 0xFF) * 19
        }

        withUnsafeTemporaryAllocation(of: Int.self, capacity: width) { rowBuf in
            withUnsafeTemporaryAllocation(of: Int.self, capacity: colCount * 4) { ringBuf in
                let rawBase = UnsafeRawPointer(base)
                for y in 0..<height {
                    let rowPtr = rawBase + y * bytesPerRow
                    let doHoriz = (y % stride) == 0
                    let needVert = y >= 1 && y <= maxVerticalY

                    if doHoriz {
                        for x in 0..<width { rowBuf[x] = bgraLuma(rowPtr, x) }
                        if horizPairs > 0 {
                            for i in 1..<(width / 2 - 1) {
                                let l0 = rowBuf[2 * i - 1], l1 = rowBuf[2 * i], l2 = rowBuf[2 * i + 1], l3 = rowBuf[2 * i + 2]
                                if max(abs(l1 - l0), abs(l2 - l1), abs(l3 - l2)) < edge { continue }
                                count.edges += 1
                                if abs((3 * l2 - l3) - (3 * l1 - l0)) > bilinearTolerance { count.breaks += 1 }
                                if abs(l2 - l1) > nearestTolerance { count.nearestBreaks += 1 }
                            }
                        }
                        if needVert {
                            let slotOffset = (y & 3) * colCount
                            for c in 0..<colCount { ringBuf[slotOffset + c] = rowBuf[c * stride] }
                        }
                    } else if needVert {
                        let slotOffset = (y & 3) * colCount
                        for c in 0..<colCount { ringBuf[slotOffset + c] = bgraLuma(rowPtr, c * stride) }
                    }

                    if y >= 4, (y & 1) == 0, y <= maxVerticalY {
                        let o0 = ((y - 3) & 3) * colCount
                        let o1 = ((y - 2) & 3) * colCount
                        let o2 = ((y - 1) & 3) * colCount
                        let o3 = (y & 3) * colCount
                        for c in 0..<colCount {
                            let l0 = ringBuf[o0 + c], l1 = ringBuf[o1 + c], l2 = ringBuf[o2 + c], l3 = ringBuf[o3 + c]
                            if max(abs(l1 - l0), abs(l2 - l1), abs(l3 - l2)) < edge { continue }
                            count.edges += 1
                            if abs((3 * l2 - l3) - (3 * l1 - l0)) > bilinearTolerance { count.breaks += 1 }
                            if abs(l2 - l1) > nearestTolerance { count.nearestBreaks += 1 }
                        }
                    }
                }
            }
        }
        return count
    }

    /// Evaluates extended-linear float16 surfaces in a single cache-friendly row-major sweep: edge strength and 2x2
    /// equality use compressed perceptual luma (matching SDR thresholds across HDR headroom), while the bilinear
    /// identity is checked in linear light where bilinear filtering actually operates.
    static func countFloat16(_ base: UnsafePointer<UInt16>, width: Int, height: Int, bytesPerRow: Int) -> Count {
        guard width >= 2, height >= 2 else { return Count() }
        let halfsPerRow = bytesPerRow / 2
        let edgeThreshold = Float(Self.edge) / 255.0
        let nearestPerceptualTolerance = Float(Self.nearestTolerance) / 255.0
        let colCount = (width + stride - 1) / stride
        let maxVerticalY = height >= 6 ? (height / 2 - 1) * 2 : 0
        let horizPairs = max(0, width / 2 - 2)
        var count = Count()

        @inline(__always)
        func lumaPair(_ row: UnsafePointer<UInt16>, _ x: Int) -> (linear: Float, perceptual: Float) {
            let p = row + x * 4
            let r = Float(Float16(bitPattern: p[0]))
            let g = Float(Float16(bitPattern: p[1]))
            let b = Float(Float16(bitPattern: p[2]))
            let raw = 0.2126 * r + 0.7152 * g + 0.0722 * b
            let linear = raw.isFinite ? max(0 as Float, raw) : 0
            let perceptual = sqrt(linear / (1.0 + linear))
            return (linear, perceptual)
        }

        withUnsafeTemporaryAllocation(of: Float.self, capacity: width * 2) { rowBuf in
            withUnsafeTemporaryAllocation(of: Float.self, capacity: colCount * 8) { ringBuf in
                let linRow = rowBuf.baseAddress!
                let percRow = linRow + width
                let linRing = ringBuf.baseAddress!
                let percRing = linRing + colCount * 4

                for y in 0..<height {
                    let rowPtr = base + y * halfsPerRow
                    let doHoriz = (y % stride) == 0
                    let needVert = y >= 1 && y <= maxVerticalY

                    if doHoriz {
                        for x in 0..<width {
                            let pair = lumaPair(rowPtr, x)
                            linRow[x] = pair.linear
                            percRow[x] = pair.perceptual
                        }
                        if horizPairs > 0 {
                            for i in 1..<(width / 2 - 1) {
                                let p0 = percRow[2 * i - 1], p1 = percRow[2 * i], p2 = percRow[2 * i + 1], p3 = percRow[2 * i + 2]
                                if max(abs(p1 - p0), abs(p2 - p1), abs(p3 - p2)) < edgeThreshold { continue }
                                count.edges += 1

                                let y0 = linRow[2 * i - 1], y1 = linRow[2 * i], y2 = linRow[2 * i + 1], y3 = linRow[2 * i + 2]
                                let bilinearTol = max(0.015 as Float, 0.03 * max(max(y0, y1), max(y2, y3)))
                                if abs((3.0 * y2 - y3) - (3.0 * y1 - y0)) > bilinearTol { count.breaks += 1 }

                                let nearestLinearTol = max(0.004 as Float, 0.01 * max(y1, y2))
                                if abs(p2 - p1) > nearestPerceptualTolerance && abs(y2 - y1) > nearestLinearTol {
                                    count.nearestBreaks += 1
                                }
                            }
                        }
                        if needVert {
                            let slotOffset = (y & 3) * colCount
                            for c in 0..<colCount {
                                let x = c * stride
                                linRing[slotOffset + c] = linRow[x]
                                percRing[slotOffset + c] = percRow[x]
                            }
                        }
                    } else if needVert {
                        let slotOffset = (y & 3) * colCount
                        for c in 0..<colCount {
                            let pair = lumaPair(rowPtr, c * stride)
                            linRing[slotOffset + c] = pair.linear
                            percRing[slotOffset + c] = pair.perceptual
                        }
                    }

                    if y >= 4, (y & 1) == 0, y <= maxVerticalY {
                        let o0 = ((y - 3) & 3) * colCount
                        let o1 = ((y - 2) & 3) * colCount
                        let o2 = ((y - 1) & 3) * colCount
                        let o3 = (y & 3) * colCount
                        for c in 0..<colCount {
                            let p0 = percRing[o0 + c], p1 = percRing[o1 + c], p2 = percRing[o2 + c], p3 = percRing[o3 + c]
                            if max(abs(p1 - p0), abs(p2 - p1), abs(p3 - p2)) < edgeThreshold { continue }
                            count.edges += 1

                            let y0 = linRing[o0 + c], y1 = linRing[o1 + c], y2 = linRing[o2 + c], y3 = linRing[o3 + c]
                            let bilinearTol = max(0.015 as Float, 0.03 * max(max(y0, y1), max(y2, y3)))
                            if abs((3.0 * y2 - y3) - (3.0 * y1 - y0)) > bilinearTol { count.breaks += 1 }

                            let nearestLinearTol = max(0.004 as Float, 0.01 * max(y1, y2))
                            if abs(p2 - p1) > nearestPerceptualTolerance && abs(y2 - y1) > nearestLinearTol {
                                count.nearestBreaks += 1
                            }
                        }
                    }
                }
            }
        }
        return count
    }
}
