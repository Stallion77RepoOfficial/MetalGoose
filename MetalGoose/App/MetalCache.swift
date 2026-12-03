import Foundation

/// The shader caches MetalGoose has built, which can go stale after a toolchain change and make a
/// correct shader misbehave. MetalGoose's Clear Metal Cache action, taken from beside its `ContentView`.
enum MetalCache {
    /// The backend has no bundle of its own; the system files its caches under the app it sits in,
    /// …/Goose HUB.app/Contents/Resources/Engines/MetalGoose/bin.
    static var bundleIdentifier: String {
        if let identifier = Bundle.main.bundleIdentifier { return identifier }
        var url = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        while url.pathComponents.count > 1 {
            url.deleteLastPathComponent()
            if url.pathExtension == "app", let identifier = Bundle(url: url)?.bundleIdentifier { return identifier }
        }
        return "com.MetalGoose"
    }

    static var pipelineCacheOverride: URL? {
        guard let override = ProcessInfo.processInfo.environment["GOOSE_PIPELINE_CACHE_DIR"], !override.isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: override, isDirectory: true)
    }

    static func defaultPipelineCacheDirectory(bundleID: String, libraryCaches: URL?) -> URL? {
        libraryCaches?
            .appendingPathComponent(bundleID, isDirectory: true)
            .appendingPathComponent("MetalGoose", isDirectory: true)
            .appendingPathComponent("PipelineCache", isDirectory: true)
    }

    static var pipelineCacheDirectory: URL? {
        if let override = pipelineCacheOverride { return override }
        let libraryCaches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
        return defaultPipelineCacheDirectory(bundleID: bundleIdentifier, libraryCaches: libraryCaches)
    }

    /// Removes MetalGoose's own entries from the system's shader and pipeline caches without touching
    /// sibling app caches (such as Goose HUB's own cache directory under the shared bundle identifier).
    static func clear() -> String {
        let fileManager = FileManager.default
        let userCache = fileManager.temporaryDirectory.deletingLastPathComponent()
            .appendingPathComponent("C", isDirectory: true)
        let libraryCaches = fileManager.urls(for: .cachesDirectory, in: .userDomainMask).first
        let targets = targetURLs(bundleID: bundleIdentifier, userCache: userCache, libraryCaches: libraryCaches)
        var removed = clear(targets: targets, fileManager: fileManager)
        if let override = pipelineCacheOverride {
            let normalizedOverride = override.standardizedFileURL.path
            let coveredByTargets = targets.contains { $0.standardizedFileURL.path == normalizedOverride }
            if !coveredByTargets, clearPipelineArchives(in: override, fileManager: fileManager) > 0 {
                removed += 1
            }
        }

        return removed > 0
            ? String(localized: "Metal cache cleared (\(removed) location(s)). Shaders will rebuild automatically on the next session.")
            : String(localized: "No Metal cache found to clear.")
    }

    static func targetURLs(bundleID: String, userCache: URL, libraryCaches: URL?) -> [URL] {
        var targets = ["com.apple.metal", "com.apple.metalfx", "com.apple.metalfe"].map {
            userCache.appendingPathComponent($0, isDirectory: true).appendingPathComponent(bundleID, isDirectory: true)
        }
        let perBundleDir = userCache.appendingPathComponent(bundleID, isDirectory: true)
        targets.append(contentsOf: ["com.apple.metal", "com.apple.metalfx", "com.apple.metalfe", "com.apple.gpuarchiver"].map {
            perBundleDir.appendingPathComponent($0, isDirectory: true)
        })
        if let libraryCaches {
            if let pipelineCache = defaultPipelineCacheDirectory(bundleID: bundleID, libraryCaches: libraryCaches) {
                targets.append(pipelineCache)
            }
            targets.append(libraryCaches.appendingPathComponent(bundleID, isDirectory: true)
                .appendingPathComponent("PipelineCache", isDirectory: true))
        }
        return targets
    }

    @discardableResult
    static func clear(targets: [URL], fileManager: FileManager = .default) -> Int {
        targets.filter { url in
            fileManager.fileExists(atPath: url.path) && (try? fileManager.removeItem(at: url)) != nil
        }.count
    }

    /// Removes MetalGoose pipeline archive files (`.mtlarc`) inside an overridden cache directory
    /// without removing unrelated files if the host shares that directory.
    @discardableResult
    static func clearPipelineArchives(in directory: URL, fileManager: FileManager = .default) -> Int {
        guard let entries = try? fileManager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else {
            return 0
        }
        return entries.filter { entry in
            entry.pathExtension == "mtlarc" && (try? fileManager.removeItem(at: entry)) != nil
        }.count
    }
}
