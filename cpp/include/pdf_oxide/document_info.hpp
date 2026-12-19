// The document information dictionary (/Info) as a native struct.
//
// Include this header when you want a `pdf_oxide::DocumentInfo` instead of the
// raw JSON object `Document::document_info_json()` returns.
//
// It is deliberately NOT included by `pdf_oxide.hpp`, for the same reason as
// `warnings.hpp`: this binding is header-only, so anything that header includes
// is compiled into every translation unit that uses it, and the vendored JSON
// parser is ~920 KB.
#ifndef PDF_OXIDE_DOCUMENT_INFO_HPP
#define PDF_OXIDE_DOCUMENT_INFO_HPP

#include <optional>
#include <stdexcept>
#include <string>

#include "pdf_oxide.hpp"
#include "vendor/nlohmann/json.hpp"

namespace pdf_oxide {

/// The document information dictionary (/Info). A field is `std::nullopt` when
/// the document does not carry that entry. Dates are raw PDF date strings
/// (e.g. `D:20090401163925-07'00'`).
struct DocumentInfo {
    std::optional<std::string> title;
    std::optional<std::string> author;
    std::optional<std::string> subject;
    std::optional<std::string> keywords;
    std::optional<std::string> creator;
    std::optional<std::string> producer;
    std::optional<std::string> creation_date;
    std::optional<std::string> modification_date;
};

/// Parse the C ABI's JSON object into a `DocumentInfo`.
///
/// @throws nlohmann::json::exception if the payload is malformed.
/// @throws std::runtime_error if the payload is well-formed JSON but not an
///         object.
inline DocumentInfo parse_document_info(const std::string& raw) {
    const auto parsed = nlohmann::json::parse(raw);
    if (!parsed.is_object()) {
        throw std::runtime_error("document info: expected a JSON object");
    }
    const auto field = [&parsed](const char* key) -> std::optional<std::string> {
        const auto it = parsed.find(key);
        if (it == parsed.end() || !it->is_string()) {
            return std::nullopt;
        }
        return it->get<std::string>();
    };
    DocumentInfo info;
    info.title = field("title");
    info.author = field("author");
    info.subject = field("subject");
    info.keywords = field("keywords");
    info.creator = field("creator");
    info.producer = field("producer");
    info.creation_date = field("creation_date");
    info.modification_date = field("mod_date");
    return info;
}

/// The document information dictionary (/Info) of `doc`.
///
/// A free function rather than a member: `Document` is declared in
/// `pdf_oxide.hpp`, which does not include the JSON parser this needs.
inline DocumentInfo document_info(const Document& doc) {
    return parse_document_info(doc.document_info_json());
}

} // namespace pdf_oxide

#endif // PDF_OXIDE_DOCUMENT_INFO_HPP
