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
/// (`demagnifyNearest`, `demagnifyBilinear`), at a quarter of the pixels. ScreenCaptureKit asked for the content's size
/// does not give it: at the best resolution it magnifies and makes small again (a one-pixel checkerboard at a fifteenth of
/// its contrast), and at the nominal one it gave the content exactly where a layer was drawn at one pixel a point, but the
/// Wine game's softened, its edges' peaks a quarter down (186 to 140), measured.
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
        static let steadyInterval = 180
        static let cutCooldown = 15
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
            if retestRequested && framesSinceTest >= Self.cutCooldown {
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

    /// Rows and columns looked at: one in `stride`, so that the test costs a fixed share of the frame (2.6 to 2.9 ms for one
    /// of 3024x1964 that is all edges, measured).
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

    static func count(_ base: UnsafePointer<UInt8>, width: Int, height: Int, bytesPerRow: Int) -> Count {
        evaluateLines(width: width, height: height) { x, y in
            let p = base + y * bytesPerRow + x * 4
            return Int(p[2]) * 54 + Int(p[1]) * 183 + Int(p[0]) * 19
        }
    }

    /// Evaluates extended-linear float16 surfaces: edge strength and 2x2 equality use compressed perceptual
    /// luma (matching SDR thresholds across HDR headroom), while the bilinear identity is checked in
    /// linear light where bilinear filtering actually operates.
    static func countFloat16(_ base: UnsafePointer<UInt16>, width: Int, height: Int, bytesPerRow: Int) -> Count {
        let halfsPerRow = bytesPerRow / 2
        let edgeThreshold = Float(Self.edge) / 255.0
        let nearestPerceptualTolerance = Float(Self.nearestTolerance) / 255.0
        var count = Count()

        @inline(__always)
        func lumaPair(_ x: Int, _ y: Int) -> (linear: Float, perceptual: Float) {
            let p = base + y * halfsPerRow + x * 4
            let r = Float(Float16(bitPattern: p[0]))
            let g = Float(Float16(bitPattern: p[1]))
            let b = Float(Float16(bitPattern: p[2]))
            let raw = 0.2126 * r + 0.7152 * g + 0.0722 * b
            let linear = raw.isFinite ? max(0 as Float, raw) : 0
            let perceptual = sqrt(linear / (1.0 + linear))
            return (linear, perceptual)
        }

        func test(_ linear: UnsafeBufferPointer<Float>, _ perceptual: UnsafeBufferPointer<Float>, length: Int) {
            for i in 1..<(length / 2 - 1) {
                let p0 = perceptual[2 * i - 1], p1 = perceptual[2 * i], p2 = perceptual[2 * i + 1], p3 = perceptual[2 * i + 2]
                guard max(abs(p1 - p0), abs(p2 - p1), abs(p3 - p2)) >= edgeThreshold else { continue }
                count.edges += 1

                let y0 = linear[2 * i - 1], y1 = linear[2 * i], y2 = linear[2 * i + 1], y3 = linear[2 * i + 2]
                let bilinearTol = max(0.015 as Float, 0.03 * max(max(y0, y1), max(y2, y3)))
                if abs((3.0 * y2 - y3) - (3.0 * y1 - y0)) > bilinearTol { count.breaks += 1 }

                let nearestLinearTol = max(0.004 as Float, 0.01 * max(y1, y2))
                if abs(p2 - p1) > nearestPerceptualTolerance && abs(y2 - y1) > nearestLinearTol {
                    count.nearestBreaks += 1
                }
            }
        }

        let capacity = max(width, height)
        var linearLine = [Float](repeating: 0, count: capacity)
        var perceptualLine = [Float](repeating: 0, count: capacity)
        linearLine.withUnsafeMutableBufferPointer { lin in
            perceptualLine.withUnsafeMutableBufferPointer { perc in
                for y in Swift.stride(from: 0, to: height, by: stride) {
                    for x in 0..<width {
                        let pair = lumaPair(x, y)
                        lin[x] = pair.linear
                        perc[x] = pair.perceptual
                    }
                    test(UnsafeBufferPointer(lin), UnsafeBufferPointer(perc), length: width)
                }
                for x in Swift.stride(from: 0, to: width, by: stride) {
                    for y in 0..<height {
                        let pair = lumaPair(x, y)
                        lin[y] = pair.linear
                        perc[y] = pair.perceptual
                    }
                    test(UnsafeBufferPointer(lin), UnsafeBufferPointer(perc), length: height)
                }
            }
        }
        return count
    }

    private static func evaluateLines(width: Int, height: Int, lumaAt: (Int, Int) -> Int) -> Count {
        let edge = Self.edge * 256
        let bilinearTolerance = Self.tolerance * 256
        let nearestTolerance = Self.nearestTolerance * 256
        var count = Count()
        // Content pixel i covers the picture's 2i and 2i+1; the first and the last are left out, where the magnification
        // clamps at the edge of the content.
        func test(_ line: UnsafeBufferPointer<Int>) {
            for i in 1..<(line.count / 2 - 1) {
                let l0 = line[2 * i - 1], l1 = line[2 * i], l2 = line[2 * i + 1], l3 = line[2 * i + 2]
                guard max(abs(l1 - l0), abs(l2 - l1), abs(l3 - l2)) >= edge else { continue }
                count.edges += 1
                if abs((3 * l2 - l3) - (3 * l1 - l0)) > bilinearTolerance { count.breaks += 1 }
                if abs(l2 - l1) > nearestTolerance { count.nearestBreaks += 1 }
            }
        }
        var line = [Int](repeating: 0, count: max(width, height))
        line.withUnsafeMutableBufferPointer { buffer in
            for y in Swift.stride(from: 0, to: height, by: stride) {
                for x in 0..<width { buffer[x] = lumaAt(x, y) }
                test(UnsafeBufferPointer(rebasing: buffer[0..<width]))
            }
            for x in Swift.stride(from: 0, to: width, by: stride) {
                for y in 0..<height { buffer[y] = lumaAt(x, y) }
                test(UnsafeBufferPointer(rebasing: buffer[0..<height]))
            }
        }
        return count
    }
}
