// The images a page paints are listed with their size and placement without
// decoding them. Surface only: the reading is tested in Rust.
#include <pdf_oxide/pdf_oxide.hpp>

#include <array>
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
    const std::string here = __FILE__;
    const std::string fixture = here.substr(0, here.find_last_of('/')) +
                                "/../../tests/fixtures/image_placements.pdf";
    auto doc = pdf_oxide::Document::open(fixture);
    auto got = doc.page_image_handles(0);
    CHECK(got.size() == 3);
    if (got.size() == 3) {
        const auto& first = got[0];
        CHECK(first.width == 16 && first.height == 16 && first.bits_per_component == 8);
        CHECK(first.colorspace == "DeviceGray");
        CHECK((first.matrix == std::array<float, 6>{200, 0, 0, 100, 50, 60}));
        CHECK(first.bbox.x == 50 && first.bbox.y == 60 && first.bbox.width == 200 &&
              first.bbox.height == 100);
        CHECK(got[1].rotation == 90);
        CHECK(!first.is_inline && got[2].is_inline);
    }
    bool refused = false;
    try {
        (void)doc.page_image_handles(9);
    } catch (const pdf_oxide::Error&) {
        refused = true;
    }
    CHECK(refused);
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("page image handles: ok");
    return 0;
}
