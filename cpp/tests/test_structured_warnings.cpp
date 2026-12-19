// test_structured_warnings — structured diagnostics as native records.
//
// The C ABI hands warnings across as a JSON array because JSON is the right WIRE
// format — it is the frozen contract, and fields can be added without touching a
// C signature. It is the wrong API format: returning the string would push the
// parsing burden onto every C++ application.
//
// The release-safety property is the unknown category. Rust's WarningCategory is
// #[non_exhaustive] and gains variants in minor releases, so `category` is a
// std::string and not an enum class — an enum would have no enumerator for the
// first unseen token, which is exactly the minor-release breakage this issue
// exists to prevent.
//
// These drive parse_warnings directly rather than a live document, so they need
// no native library and can feed a category that does not exist yet.
#include <pdf_oxide/warnings.hpp>

#include <cstdio>
#include <string>

static int g_failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

int main() {
    // The one that matters: a token this binding has never seen survives the
    // round trip verbatim, and does not throw.
    {
        const auto got = pdf_oxide::parse_warnings(
            R"([{"category":"a_category_from_a_future_release","page":3,)"
            R"("message":"something new happened","spec_section":"9.9.9"}])");
        CHECK(got.size() == 1);
        CHECK(got[0].category == "a_category_from_a_future_release");
        CHECK(got[0].page == 3);
    }

    // Records, not a string.
    {
        const auto got = pdf_oxide::parse_warnings(
            R"([{"category":"spec_violation","page":0,)"
            R"("message":"SPEC VIOLATION: No newline after stream keyword",)"
            R"("spec_section":"7.3.8.1"}])");
        CHECK(got.size() == 1);
        CHECK(got[0].category == pdf_oxide::warning_category::spec_violation);
        CHECK(got[0].page == 0);
        CHECK(got[0].spec_section == "7.3.8.1");
        CHECK(!got[0].is_document_scoped());
    }

    // nullopt and 0 are different answers: a document-scoped warning (xref
    // recovery, trailer parse) has no page at all.
    {
        const auto got = pdf_oxide::parse_warnings(
            R"([{"category":"xref_recovery","page":null,)"
            R"("message":"Xref table corrupt; reconstructing","spec_section":null}])");
        CHECK(got.size() == 1);
        CHECK(!got[0].page.has_value());
        CHECK(!got[0].spec_section.has_value());
        CHECK(got[0].is_document_scoped());
    }

    // A clean document is the common case. Every "nothing to report" shape must
    // be an empty vector, or callers learn to swallow the exception and stop
    // noticing the real ones.
    for (const std::string& raw :
         {std::string(""), std::string("[]"), std::string("null")}) {
        CHECK(pdf_oxide::parse_warnings(raw).empty());
    }

    // Forward compatibility in the other direction: new FIELDS are ignored too.
    {
        const auto got = pdf_oxide::parse_warnings(
            R"([{"category":"font","page":1,"message":"m","spec_section":null,)"
            R"("severity":"advisory","introduced_in":"0.4.0"}])");
        CHECK(got.size() == 1);
        CHECK(got[0].category == pdf_oxide::warning_category::font);
        CHECK(got[0].page == 1);
    }

    // Malformed input is a real error. Without this, every permissive case above
    // could be satisfied by a parse that never fails and returns nothing.
    {
        bool threw = false;
        try {
            pdf_oxide::parse_warnings(R"([{"category":)");
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        bool threw = false;
        try {
            pdf_oxide::parse_warnings(R"({"category":"font"})");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }

    // Order and per-entry pages survive: the parse is not collapsing entries.
    {
        const auto got = pdf_oxide::parse_warnings(
            R"([{"category":"type3_font","page":0,"message":"a","spec_section":null},)"
            R"({"category":"encryption","page":2,"message":"b","spec_section":null},)"
            R"({"category":"font","page":null,"message":"c","spec_section":null}])");
        CHECK(got.size() == 3);
        CHECK(got[0].message == "a" && got[1].message == "b" && got[2].message == "c");
        CHECK(got[1].page == 2);
        CHECK(!got[2].page.has_value());
    }

    // Log output must not invent a page for a warning that has none.
    {
        pdf_oxide::Warning paged{"font", 4, "m", std::nullopt};
        pdf_oxide::Warning scoped{"xref_recovery", std::nullopt, "m", std::nullopt};
        CHECK(paged.to_string() == "[font] p4: m");
        CHECK(scoped.to_string() == "[xref_recovery] m");
    }

    if (g_failures == 0) {
        std::printf("test_structured_warnings: all checks passed\n");
    }
    return g_failures == 0 ? 0 : 1;
}
