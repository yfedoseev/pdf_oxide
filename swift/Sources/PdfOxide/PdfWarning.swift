// Structured diagnostics as native records.

import Foundation

/// One structured diagnostic raised while a document was parsed.
///
/// The C ABI hands warnings across as a JSON array because JSON is the right
/// *wire* format — it is the frozen contract, and fields can be added without
/// touching a C signature. It is the wrong API format, so the parse happens
/// here rather than in every application.
///
/// `category` is a `String` and deliberately **not** an `enum`. The Rust
/// `WarningCategory` it mirrors is `#[non_exhaustive]` and gains variants in
/// minor releases; a Swift `enum` with a `String` raw value would make
/// `Decodable` synthesis *fail to decode* the first token it had never seen,
/// turning a routine minor release into a thrown error for every caller.
/// Compare against ``Category`` when you recognise a token, and pass anything
/// else through.
public struct PdfWarning: Decodable, Equatable, Hashable, Sendable {
    /// The snake_case category token, e.g. `"spec_violation"`. An OPEN set —
    /// never switch over it exhaustively.
    public let category: String

    /// The 0-based page index, or `nil` for a document-scoped warning (xref
    /// recovery, trailer parse, and so on). `nil` and `0` are different
    /// answers, which is why this is optional.
    public let page: Int?

    /// Free-form message, matching the library's log output.
    public let message: String

    /// The ISO 32000-1 clause, e.g. `"7.3.8.1"`, or `nil` when the warning
    /// references none.
    public let specSection: String?

    /// The wire is snake_case; the API is Swift-cased.
    private enum CodingKeys: String, CodingKey {
        case category
        case page
        case message
        case specSection = "spec_section"
    }

    public init(category: String, page: Int?, message: String, specSection: String?) {
        self.category = category
        self.page = page
        self.message = message
        self.specSection = specSection
    }

    /// True when the warning belongs to the document rather than to a page.
    public var isDocumentScoped: Bool { page == nil }

    /// The category tokens known when this binding was generated. The set is
    /// open: treat an unlisted token as valid and pass it through. Declared as
    /// `String` constants rather than an `enum` precisely so an unknown token
    /// cannot fail to decode.
    public enum Category {
        /// PDF spec violations during xref / stream / content-stream parsing.
        public static let specViolation = "spec_violation"
        /// Font has no `ToUnicode`; falling back to the AGL / CID chain.
        public static let toUnicodeMissing = "to_unicode_missing"
        /// Xref table corrupt; reconstructed by scan.
        public static let xrefRecovery = "xref_recovery"
        /// Content stream exceeded the operator cap; truncated.
        public static let operatorCapExceeded = "operator_cap_exceeded"
        /// Type 3 font detected.
        public static let type3Font = "type3_font"
        /// Unexpected EOF while reading an object.
        public static let eofPremature = "eof_premature"
        /// Encryption / decryption related warning.
        public static let encryption = "encryption"
        /// Other font warnings.
        public static let font = "font"
    }

    /// Parse the C ABI's JSON array into records.
    ///
    /// Every "nothing to report" shape is an empty array and not a thrown
    /// error: a clean document is the common case, and a caller who learns to
    /// `try?` this stops noticing the real failures.
    ///
    /// - Throws: a `DecodingError` if the payload is malformed or is not an
    ///   array of objects.
    public static func parseList(_ raw: String) throws -> [PdfWarning] {
        if raw.isEmpty || raw == "[]" || raw == "null" { return [] }
        guard let data = raw.data(using: .utf8) else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "structured warnings: not valid UTF-8"))
        }
        return try JSONDecoder().decode([PdfWarning].self, from: data)
    }
}

extension PdfWarning: CustomStringConvertible {
    public var description: String {
        isDocumentScoped
            ? "[\(category)] \(message)"
            : "[\(category)] p\(page!): \(message)"
    }
}
