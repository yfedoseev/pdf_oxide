// The document and page reads, the conversion options, the content-stream
// text order and the declared font metrics are reachable from C++. Surface
// only: each method exists, answers in its shape on the shared synthetic
// fixture, and one value round-trips; semantics are tested in Rust.
#include <pdf_oxide/pdf_oxide.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static std::string fixture(const std::string& name = "read_surface.pdf") {
    std::string rel = "tests/fixtures/" + name;
    std::string here = __FILE__; // .../cpp/tests/this.cpp when built by CMake
    for (int i = 0; i < 3 && here.find('/') != std::string::npos; ++i)
        here = here.substr(0, here.find_last_of('/'));
    std::string own = here;
    own.append("/").append(rel);
    std::string up = "../";
    up.append(rel);
    std::string up2 = "../../";
    up2.append(rel);
    for (const std::string& candidate : {own, up, up2}) {
        if (std::ifstream(candidate).good())
            return candidate;
    }
    return rel;
}

static char first_of(const std::string& json) { return json.empty() ? '\0' : json[0]; }

int main() {
    auto doc = pdf_oxide::Document::open(fixture());

    // Each read answers JSON of its shape.
    for (const std::string& j : {doc.effective_metadata_json()})
        CHECK(first_of(j) == '{');
    for (const std::string& j :
         {doc.file_identifier_json(), doc.document_additional_actions_json(),
          doc.signature_field_constraints_json(), doc.extensions_json(),
          doc.collection_items_json(), doc.alternate_presentations_json(),
          doc.related_files_json(), doc.document_javascript_json(),
          doc.associated_files_json(), doc.piece_info_json(),
          doc.page_font_descriptors_json(0), doc.page_viewports_json(0),
          doc.page_additional_actions_json(0), doc.three_d_json(0),
          doc.rich_media_json(0), doc.associated_files_json(0), doc.piece_info_json(0),
          doc.name_tree_json("Dests")})
        CHECK(first_of(j) == '[');
    for (const std::string& j :
         {doc.optional_content_json(), doc.web_capture_json(),
          doc.page_xmp_metadata_json(0), doc.page_thumbnail_json(0),
          doc.separation_info_json(0), doc.page_box_color_info_json(0),
          doc.structure_element_by_id_json("no-such-id")})
        CHECK(j == "null");
    CHECK(first_of(doc.page_transition_json(0)) == '{');
    CHECK(first_of(doc.page_last_modified_json(0)) == '{');
    CHECK(doc.page_user_unit_json(0) == "2.0");
    CHECK(doc.page_tab_order_json(0) == "\"Structure\"");
    CHECK(doc.page_display_duration_json(0) == "5.0");
    CHECK(doc.effective_metadata_json().find("\"title\":\"Read surface\"") !=
          std::string::npos);
    bool threw = false;
    try {
        doc.name_tree_json("NoSuchTree");
    } catch (const pdf_oxide::Error&) {
        threw = true;
    }
    CHECK(threw);

    // Conversions with options.
    const std::string off = R"({"include_artifacts": false})";
    CHECK(doc.to_plain_text(0, std::string("{}")).find("Running header") !=
          std::string::npos);
    for (const std::string& out :
         {doc.to_markdown(0, off), doc.to_html(0, off), doc.to_plain_text(0, off),
          doc.to_markdown_all(off), doc.to_html_all(off), doc.to_plain_text_all(off)}) {
        CHECK(out.find("Running header") == std::string::npos);
        CHECK(out.find("Ledger") != std::string::npos);
    }
    threw = false;
    try {
        doc.to_html(0, std::string(R"({"include_artefacts": false})"));
    } catch (const pdf_oxide::Error&) {
        threw = true;
    }
    CHECK(threw);

    // The characters read without the font's /ToUnicode, which is one letter off.
    {
        const auto off =
            pdf_oxide::Document::open(fixture("to_unicode_one_letter_off.pdf"));
        const auto read = [&](bool use_to_unicode) {
            std::string text;
            for (const auto& c : off.extract_chars(
                     0, pdf_oxide::ReadingOrder::TopToBottom, use_to_unicode))
                text += static_cast<char>(c.character);
            return text;
        };
        CHECK(read(true) == "tbu");
        CHECK(read(false) == "sat");
    }

    // Spans and chars in content-stream order, with their metrics.
    const std::string spans = doc.spans_json(0, pdf_oxide::ReadingOrder::ContentStream);
    const auto at = [&](const char* t) {
        return spans.find(std::string("\"text\":\"") + t + "\"");
    };
    CHECK(at("tail") < at("Title") && at("Title") < at("Bo") && at("Bo") < at("dy"));
    CHECK(spans.find("\"sequence\"") != std::string::npos);
    const auto chars = doc.extract_chars(0, pdf_oxide::ReadingOrder::ContentStream);
    for (std::size_t i = 1; i < chars.size(); ++i)
        CHECK(chars[i - 1].sequence <= chars[i].sequence);
    threw = false;
    try {
        doc.extract_chars(0, pdf_oxide::ReadingOrder::ColumnAware);
    } catch (const pdf_oxide::Error&) {
        threw = true;
    }
    CHECK(threw);
    bool found = false;
    for (const auto& c : doc.extract_chars(0)) {
        if (c.character != 'L')
            continue;
        found = true;
        CHECK(c.font_ascent && std::fabs(*c.font_ascent - 0.8f) < 1e-4f);
        CHECK(c.font_descent && std::fabs(*c.font_descent + 0.2f) < 1e-4f);
        CHECK(c.rendered_advance > 0 && c.matrix.has_value());
        for (float v : c.color)
            CHECK(v >= 0.0f && v <= 1.0f);
        // A stroke colour, where there is one, is in range (absent reads as black).
        for (float v : c.stroke_color.value_or(std::array<float, 3>{0.0f, 0.0f, 0.0f}))
            CHECK(v >= 0.0f && v <= 1.0f);
        CHECK(c.render_mode <= 7);
        CHECK(c.is_visible() == (c.render_mode != 3 && c.render_mode != 7));
    }
    CHECK(found);

    if (g_failures == 0)
        std::puts("test_reads_options_and_text_order: ok");
    return g_failures == 0 ? 0 : 1;
}
