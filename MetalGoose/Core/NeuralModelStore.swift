import Foundation

/// Persists which Neural Engine model shapes have been compiled for the current macOS build and
/// app identifier, so launches do not needlessly recompile models the system already keeps on disk,
/// while OS updates invalidate the record cleanly.
enum NeuralModelStore {

    static let compiledSizesKey = "NeuralEngineCompiledSizes"
    static let compiledStampKey = "NeuralEngineCompiledStamp"
    static let rememberedSizesKey = "NeuralEngineModelSizes"
    static let rememberedCount = 8

    static func cacheStamp(osVersion: String = ProcessInfo.processInfo.operatingSystemVersionString,
                           bundleID: String) -> String {
        "v1|\(osVersion)|\(bundleID)"
    }

    /// The shipped shapes that `NeuralSizes.ladder` actually uses on this machine, finest first.
    static func requiredSizes(limits: NeuralSizes.Limits) -> [NeuralSizes.Size] {
        NeuralSizes.shipped.filter {
            ($0.width >= 832 || $0.height >= 832)
                && NeuralSizes.accepts(width: $0.width, height: $0.height, limits: limits)
        }
    }

    /// All shapes compiled by the explicit model precompilation action: required ladder shapes first,
    /// followed by any remembered custom window sizes accepted by this machine's limits.
    static func compilationTargets(limits: NeuralSizes.Limits,
                                   remembered: [NeuralSizes.Size]) -> [NeuralSizes.Size] {
        var result: [NeuralSizes.Size] = []
        var seen: Set<NeuralSizes.Size> = []
        for size in requiredSizes(limits: limits) + remembered {
            guard NeuralSizes.accepts(width: size.width, height: size.height, limits: limits),
                  seen.insert(size).inserted else { continue }
            result.append(size)
        }
        return result
    }

    /// True once every required ladder shape has been compiled under the current cache stamp.
    static func isReady(compiled: Set<NeuralSizes.Size>, required: [NeuralSizes.Size]) -> Bool {
        required.allSatisfy { compiled.contains($0) }
    }

    static func loadCompiled(defaults: UserDefaults = .standard, stamp: String) -> Set<NeuralSizes.Size> {
        guard defaults.string(forKey: compiledStampKey) == stamp else {
            defaults.removeObject(forKey: compiledSizesKey)
            return []
        }
        return Set(decodeSizes(defaults.array(forKey: compiledSizesKey)))
    }

    static func saveCompiled(_ sizes: Set<NeuralSizes.Size>, defaults: UserDefaults = .standard, stamp: String) {
        let sorted = sizes.sorted { ($0.pixels, $0.width, $0.height) > ($1.pixels, $1.width, $1.height) }
        defaults.set(stamp, forKey: compiledStampKey)
        defaults.set(encodeSizes(sorted), forKey: compiledSizesKey)
    }

    static func loadRemembered(defaults: UserDefaults = .standard) -> [NeuralSizes.Size] {
        decodeSizes(defaults.array(forKey: rememberedSizesKey))
    }

    static func saveRemembered(_ ladder: [NeuralSizes.Size], defaults: UserDefaults = .standard) {
        let own = ladder.filter { !NeuralSizes.shipped.contains($0) }
        guard !own.isEmpty else { return }
        let sizes = own + loadRemembered(defaults: defaults).filter { !own.contains($0) }
        defaults.set(encodeSizes(Array(sizes.prefix(rememberedCount))), forKey: rememberedSizesKey)
    }

    private static func decodeSizes(_ raw: [Any]?) -> [NeuralSizes.Size] {
        guard let pairs = raw as? [[Int]] else { return [] }
        return pairs.compactMap { pair in
            guard pair.count == 2, pair[0] > 0, pair[1] > 0 else { return nil }
            return NeuralSizes.Size(width: pair[0], height: pair[1])
        }
    }

    private static func encodeSizes(_ sizes: [NeuralSizes.Size]) -> [[Int]] {
        sizes.map { [$0.width, $0.height] }
    }
}
