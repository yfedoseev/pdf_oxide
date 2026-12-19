// A value the document does not have is read as no value, not as an error:
// the C ABI returns null with code 0 for an absent string, and a link
// annotation has no /Contents and no /T.
#include <pdf_oxide/pdf_oxide.hpp>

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
    auto db = pdf_oxide::DocumentBuilder::create();
    auto pg = db.page(595.0f, 842.0f);
    pg.font("Helvetica", 12.0f).text("A link").link_url("https://example.com/").done();
    auto doc = pdf_oxide::Document::open_from_bytes(db.build());

    try {
        auto annotations = doc.page_annotations(0);
        CHECK(annotations.size() == 1);
        if (!annotations.empty()) {
            CHECK(!annotations[0].content.has_value());
            CHECK(!annotations[0].author.has_value());
        }
    } catch (const pdf_oxide::Error& e) {
        std::fprintf(stderr, "FAIL page_annotations threw: %s\n", e.what());
        ++g_failures;
    }

    try {
        CHECK(!doc.get_dss().has_value());
    } catch (const pdf_oxide::Error& e) {
        std::fprintf(stderr, "FAIL get_dss threw: %s\n", e.what());
        ++g_failures;
    }

    if (g_failures == 0) {
        std::printf("ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}
