import Foundation

/// Builds a strict code-signing requirement string for the self-updater.
enum UpdateRequirement {
    static func requirementString(bundleIdentifier: String?, teamIdentifier: String?) -> String? {
        guard let bundleIdentifier, !bundleIdentifier.isEmpty,
              let teamIdentifier, !teamIdentifier.isEmpty,
              teamIdentifier.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }) else {
            return nil
        }
        let escapedID = bundleIdentifier
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "anchor apple generic and identifier \"\(escapedID)\" and certificate leaf[subject.OU] = \"\(teamIdentifier)\""
    }
}
