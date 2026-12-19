// A search match carries the box of each text run it touches and whether
// those boxes were measured; a PDF/X result lists its warnings and the rules
// it did not check. Surface only: the measuring is tested in Rust.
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
    auto doc = pdf_oxide::Document::open_from_bytes(
        pdf_oxide::Pdf::from_text("One Two\nThree Four").to_bytes());
    auto hits = doc.search_all("Two Three", true);
    CHECK(hits.size() == 1);
    if (hits.size() == 1) {
        const auto& m = hits[0];
        CHECK(m.span_boxes.size() == 2);
        for (const auto& b : m.span_boxes) {
            CHECK(b.width > 0 && b.height > 0);
            CHECK(b.x >= m.bbox.x - 0.01f);
            CHECK(b.x + b.width <= m.bbox.x + m.bbox.width + 0.01f);
        }
        CHECK(m.bbox_from_glyphs);
    }

    auto x = doc.validate_pdf_x(2);
    auto unchecked = x.unchecked_rules();
    CHECK(!unchecked.empty());
    for (const auto& r : unchecked)
        CHECK(!r.empty());
    (void)x.warnings();

    if (g_failures == 0)
        std::printf("ok\n");
    return g_failures == 0 ? 0 : 1;
}
