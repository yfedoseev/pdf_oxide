// An open document reads each page's boundary boxes without an editor.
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

static bool same(const pdf_oxide::Bbox& a, const pdf_oxide::Bbox& b) {
    return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height;
}

int main() {
    auto doc = pdf_oxide::Document::open_from_bytes(
        pdf_oxide::Pdf::from_markdown("# Boxes\n\nBody.\n").to_bytes());
    auto media = doc.page_get_media_box(0);
    CHECK(media.width > 0 && media.height > 0);
    CHECK(same(doc.page_get_crop_box(0), media));
    CHECK(same(doc.page_get_art_box(0), media));
    CHECK(same(doc.page_get_bleed_box(0), media));
    CHECK(same(doc.page_get_trim_box(0), media));

    int code = 0;
    try {
        (void)doc.page_get_media_box(99);
    } catch (const pdf_oxide::Error& e) {
        code = e.code();
    }
    CHECK(code != 0);

    if (g_failures == 0)
        std::printf("ok\n");
    return g_failures == 0 ? 0 : 1;
}
