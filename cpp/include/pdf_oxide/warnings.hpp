// Structured diagnostics as native records.
//
// Include this header when you want `pdf_oxide::Warning` records instead of the
// raw JSON array `Document::structured_warnings_json()` returns.
//
// It is deliberately NOT included by `pdf_oxide.hpp`. This binding is
// header-only, so anything that header includes is compiled into every
// translation unit that uses it, and the vendored JSON parser is ~920 KB.
// Consumers who never read warnings should not pay for it.
#ifndef PDF_OXIDE_WARNINGS_HPP
#define PDF_OXIDE_WARNINGS_HPP

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "pdf_oxide.hpp"
#include "vendor/nlohmann/json.hpp"

namespace pdf_oxide {

/// One structured diagnostic raised while a document was parsed.
///
/// `category` is a `std::string` and deliberately NOT an `enum class`. The Rust
/// `WarningCategory` it mirrors is `#[non_exhaustive]` and gains variants in
/// minor releases; an enum would have no enumerator for the first token it had
/// never seen, so a routine minor release would become a parse failure for every
/// consumer. Compare against the `warning_category` constants when you recognise
/// a token, and pass anything else through.
struct Warning {
    /// The snake_case token, e.g. `"spec_violation"`. An OPEN set — never
    /// switch over it exhaustively.
    std::string category;

    /// The 0-based page index, or `std::nullopt` for a document-scoped warning
    /// (xref recovery, trailer parse). `nullopt` and `0` are different answers,
    /// which is why this is optional rather than an int defaulting to zero.
    std::optional<int> page;

    /// Free-form message, matching the library's log output.
    std::string message;

    /// The ISO 32000-1 clause, e.g. `"7.3.8.1"`, or `std::nullopt`.
    std::optional<std::string> spec_section;

    /// True when the warning belongs to the document rather than to a page.
    bool is_document_scoped() const noexcept { return !page.has_value(); }

    /// `[category] pN: message`, or `[category] message` when there is no page.
    std::string to_string() const {
        return page ? "[" + category + "] p" + std::to_string(*page) + ": " + message
                    : "[" + category + "] " + message;
    }
};

/// The category tokens known when this binding was generated. The set is open:
/// treat an unlisted token as valid and pass it through.
namespace warning_category {
/// PDF spec violations during xref / stream / content-stream parsing.
inline constexpr const char* spec_violation = "spec_violation";
/// Font has no `ToUnicode`; falling back to the AGL / CID chain.
inline constexpr const char* to_unicode_missing = "to_unicode_missing";
/// Xref table corrupt; reconstructed by scan.
inline constexpr const char* xref_recovery = "xref_recovery";
/// Content stream exceeded the operator cap; truncated.
inline constexpr const char* operator_cap_exceeded = "operator_cap_exceeded";
/// Type 3 font detected.
inline constexpr const char* type3_font = "type3_font";
/// Unexpected EOF while reading an object.
inline constexpr const char* eof_premature = "eof_premature";
/// Encryption / decryption related warning.
inline constexpr const char* encryption = "encryption";
/// Other font warnings.
inline constexpr const char* font = "font";
} // namespace warning_category

/// Parse the C ABI's JSON array into records.
///
/// JSON is the right WIRE format across the ABI — it is the frozen contract, and
/// fields can be added without touching a C signature — but it is the wrong API
/// format, so the parse happens here rather than in every application.
///
/// Every "nothing to report" payload yields an empty vector rather than
/// throwing: a clean document is the common case, and a caller who learns to
/// wrap this in a try/catch stops noticing the real failures.
///
/// @throws nlohmann::json::exception if the payload is malformed.
/// @throws std::runtime_error if the payload is well-formed JSON but not an
///         array.
inline std::vector<Warning> parse_warnings(const std::string& raw) {
    if (raw.empty() || raw == "[]" || raw == "null") {
        return {};
    }
    const auto parsed = nlohmann::json::parse(raw);
    if (!parsed.is_array()) {
        throw std::runtime_error("structured warnings: expected a JSON array");
    }
    std::vector<Warning> out;
    out.reserve(parsed.size());
    for (const auto& e : parsed) {
        Warning w;
        // Field by field, checking the type rather than relying on `get<T>` to
        // throw: a future release may change a field's type as well as add
        // one, and an unreadable field should not discard the whole array.
        if (e.contains("category") && e["category"].is_string()) {
            w.category = e["category"].get<std::string>();
        }
        if (e.contains("page") && e["page"].is_number_integer()) {
            w.page = e["page"].get<int>();
        }
        if (e.contains("message") && e["message"].is_string()) {
            w.message = e["message"].get<std::string>();
        }
        if (e.contains("spec_section") && e["spec_section"].is_string()) {
            w.spec_section = e["spec_section"].get<std::string>();
        }
        out.push_back(std::move(w));
    }
    return out;
}

/// The document's structured diagnostics as records. Non-destructive: a later
/// call returns the same entries plus any raised since.
///
/// A free function rather than a member: `Document` is declared in
/// `pdf_oxide.hpp`, which does not include the JSON parser this needs.
inline std::vector<Warning> structured_warnings(const Document& doc) {
    return parse_warnings(doc.structured_warnings_json());
}

/// As `structured_warnings`, but drains: the returned entries are removed, so a
/// batch pipeline can read per document without the sink growing across the run.
inline std::vector<Warning> take_structured_warnings(const Document& doc) {
    return parse_warnings(doc.take_structured_warnings_json());
}

} // namespace pdf_oxide

#endif // PDF_OXIDE_WARNINGS_HPP
